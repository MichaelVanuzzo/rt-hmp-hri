# processor for the hri model.

import numpy as np
from typing import Optional
from ....base_processor import BaseProcessor

import os
import yaml
import argparse
import torch
import math
from ..model.AttModel import AttModel
from hmp_utils import ForwardKinematics, SmplConstants, BodyModelType, RotConverter


class HriProcessor(BaseProcessor):
    """Real-time processor wrapper for the HRI (HisRepItself) human motion prediction model."""

    def __init__(
        self,
        config_file_path: str,
    ) -> None:
        """
        Initialize HRI Processor.

        Args:
            config_file_path: Path to YAML configuration file
        """
        # Enable CUDA optimizations for better performance
        torch.backends.cudnn.benchmark = True  # Auto-tune algorithms for your input sizes
        torch.backends.cuda.matmul.allow_tf32 = True  # Use TensorFloat-32 for matmul (Ampere GPUs)
        torch.backends.cudnn.allow_tf32 = True  # Use TensorFloat-32 for cuDNN

        # Load the config file
        with open(config_file_path, "r") as f:
            yaml_args = yaml.safe_load(f)
        self.opt = argparse.Namespace(**yaml_args)

        if self.opt.body_model_type != "smpl":
            raise NotImplementedError(
                f"HriProcessor only supports body_model_type='smpl' (got '{self.opt.body_model_type}')"
            )

        self._apply_root_rotation = getattr(self.opt, "apply_root_rotation", True)

        # Initialize the model
        self.model = AttModel(
            in_features=self.opt.in_features,
            kernel_size=self.opt.kernel_size,
            d_model=self.opt.d_model,
            num_stage=self.opt.num_stage,
            dct_n=self.opt.dct_n,
        )

        # Move model to GPU
        self.model.cuda()

        # Load the checkpoint
        self.opt.checkpoint = os.path.join(os.path.expanduser(self.opt.ckpt), "ckpt_best.pth.tar")
        if not os.path.exists(self.opt.checkpoint):
            raise FileNotFoundError(f"Checkpoint file not found: {self.opt.checkpoint}")
        checkpoint = torch.load(self.opt.checkpoint, weights_only=False)
        self.model.load_state_dict(checkpoint["state_dict"])

        # Set the model to evaluation mode
        self.model.eval()

        # Initialize configuration variables needed for optimization
        # (must be done BEFORE _apply_model_optimization)
        self.dim_used = np.arange(4, 22).tolist()
        self.out_net = self.opt.dct_n - self.opt.kernel_size
        self.itera = math.ceil(self.opt.output_n / self.out_net)

        # Apply optimization based on user preference
        self._apply_model_optimization()

        # Pre-allocate tensors for inference to avoid repeated allocations
        self._preallocate_tensors()

        if self.opt.body_model_type == "smpl":
            # Forward kinematic processor
            self.fk_processor = ForwardKinematics(SmplConstants.OFFSETS, SmplConstants.PARENTS)
            self.fk_processor.set_body_model_type(SmplConstants.BODY_MODEL_TYPE)

    def _apply_model_optimization(self):
        """Apply torch.compile optimization if GPU supports it."""
        try:
            if torch.cuda.get_device_capability()[0] >= 7:
                self.model = torch.compile(self.model, mode="reduce-overhead")
                print("✓ HRI model compiled with torch.compile")
                print("  Expected speedup: 30-50%")
            else:
                print("Warning: GPU compute capability < 7.0, torch.compile disabled")
        except Exception as e:
            print(f"Warning: Could not compile model with torch.compile: {e}")

    def _preallocate_tensors(self):
        """Pre-allocate GPU tensors to avoid repeated allocations during inference."""
        # Determine number of joints based on body model type (h36m: 1 trans + 32 joints = 33)
        num_joints = 33 if self.opt.body_model_type == "h36m" else 24

        # Pre-allocate tensors on GPU
        self._input_tensor = torch.zeros((1, self.opt.input_n, len(self.dim_used) * 3), dtype=torch.float32, device="cuda")
        self._prediction_tensor = torch.zeros((1, self.opt.output_n, num_joints, 3), dtype=torch.float32, device="cuda")

    def process(
        self,
        rots: np.ndarray,
        trans: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Run HRI forward inference on an input pose sequence and return predicted joint positions."""

        # check number of input frames
        if rots.shape[0] != self.opt.input_n:
            raise ValueError(f"The number of input frames ({rots.shape[0]}) does not match the value in the config file ({self.opt.input_n}).")

        # preliminary operations, different for the various model types
        if self.opt.body_model_type == "h36m":
            # add translation to reach 99 dim
            if trans is None:
                trans = np.zeros([rots.shape[0], 1, 3])
            model_input = np.concatenate([trans, rots], axis=1)
        elif self.opt.body_model_type == "smpl":
            # apply forward kinematic
            model_input = self.fk_processor.compute_fk(rots, apply_root_rotation=False)
            # multiply by 1000 to convert to mm
            model_input *= 1000

        # get the number of joints
        num_joints = model_input.shape[1]

        hands_direction = {}
        hands_direction["left"] = model_input[-1, 22, :] - model_input[-1, 20, :]  # left wrist to left hand
        hands_direction["right"] = model_input[-1, 23, :] - model_input[-1, 21, :]  # right wrist to right hand

        # take only the dimensions used by the model and reshape to (batch_size=1, frames, len(dim_used) * 3)
        model_input = model_input[:, self.dim_used, :].reshape([1, self.opt.input_n, len(self.dim_used) * 3])

        with torch.no_grad():
            # Reuse pre-allocated tensor instead of creating new one
            self._input_tensor.copy_(torch.from_numpy(model_input))

            # use the model, the output shape is (1, dct_n, itera, len(dim_used) * 3)
            model_output: torch.Tensor = self.model(
                self._input_tensor,
                input_n=self.opt.input_n,
                output_n=self.out_net,
                itera=self.itera,
            )

            # take only the last out_net frames from each iteration, shape: (1, out_net, itera, len(dim_used) * 3)
            model_output = model_output[:, self.opt.kernel_size :]

            # transpose out_net and itera dimensions, then reshape to (1, itera * out_net, len(dim_used) * 3)
            model_output = model_output.transpose(1, 2).reshape([1, self.out_net * self.itera, -1])

            # take only the first output_n frames, shape: (1, output_n, len(dim_used) * 3)
            model_output = model_output[:, : self.opt.output_n]

            # Reuse pre-allocated prediction tensor
            self._prediction_tensor.zero_()

            # fill the prediction tensor with the model output
            self._prediction_tensor[:, :, self.dim_used, :] = model_output.reshape([1, self.opt.output_n, len(self.dim_used), 3])

            # reshape to (frames, joints, 3) and convert to numpy
            prediction = self._prediction_tensor.reshape([self.opt.output_n, num_joints, 3]).cpu().numpy()

        # final operations, different for the various model types
        if self.opt.body_model_type == "h36m":
            # remove translation
            prediction = prediction[:, 1:]
        elif self.opt.body_model_type == "smpl":
            # divide by 1000 to convert back to m
            prediction /= 1000

            # replace the first 4 joints with the smpl offsets (not present in the output)
            prediction[:, :4, :] = np.repeat(
                np.expand_dims(SmplConstants.OFFSETS[:4], axis=0),
                self.opt.output_n,
                axis=0,
            )

            # Normalize the hands direction vector
            for hand, direction in hands_direction.items():
                direction_norm = np.linalg.norm(direction)
                direction_norm = direction_norm if direction_norm != 0 else 1  # Avoid division by zero
                hands_direction[hand] = direction / direction_norm

            # Calculate the new positions for the hands that are not in the model output
            prediction[:, 22, :] = self.calculate_offset_positions(prediction[:, 20, :], hands_direction["left"], 0.1)
            prediction[:, 23, :] = self.calculate_offset_positions(prediction[:, 21, :], hands_direction["right"], 0.1)

            if self._apply_root_rotation:
                # save original pelvis position
                original_pelvis = prediction[:, 0, :]

                # get the pelvis rotation of the last input frame as rotation matrix
                pelvis_rot_mat = RotConverter.aa2rotmat(rots[-1, 0, :])

                # rotate the prediction with the pelvis rotation
                prediction = prediction @ pelvis_rot_mat.T

                # get the new pelvis position
                new_pelvis = prediction[:, 0, :]

                # calculate the translation to apply to the prediction
                translation_pelvis = new_pelvis - original_pelvis

                # apply the translation to the prediction
                prediction -= translation_pelvis[:, np.newaxis, :]

        return prediction, None

    def get_model_frames(self) -> tuple[int, int]:
        return self.opt.input_n, self.opt.output_n

    def get_framerate(self) -> int:
        return self.opt.framerate

    def get_body_model_type(self) -> BodyModelType:
        if self.opt.body_model_type == "h36m":
            return BodyModelType.H36M
        elif self.opt.body_model_type == "smpl":
            return BodyModelType.SMPL
        else:
            raise NotImplementedError(f"Invalid body model type: {self.opt.body_model_type}")

    def forward_kinematic_in_process(self) -> bool:
        # forward kinematic is applied only for smpl
        return self.opt.body_model_type == "smpl"

    def set_apply_root_rotation(self, apply_root_rotation: bool) -> None:
        self._apply_root_rotation = bool(apply_root_rotation)

    @staticmethod
    def calculate_offset_positions(poses: np.ndarray, movement_direction: np.ndarray, distance: float) -> np.ndarray:
        """
        Calculate new positions by moving in a specified direction.

        Args:
            poses: numpy array of shape (frames, 3)
            movement_direction: numpy array of shape (frames, 3) or (3,) - direction vector(s)
            distance: float - distance to move

        Returns:
            numpy array of shape (frames, 3) - new positions
        """
        if poses.ndim != 2 or poses.shape[1] != 3:
            raise ValueError("poses must be a 2D array with shape (frames, 3)")

        if movement_direction.ndim == 1:
            if movement_direction.shape[0] != 3:
                raise ValueError("movement_direction must be a 1D array with shape (3,) or 2D array with shape (frames, 3)")
            movement_vector = movement_direction * distance
        elif movement_direction.ndim == 2:
            if movement_direction.shape != poses.shape:
                raise ValueError("movement_direction must have the same shape as poses when 2D")
            movement_vector = movement_direction * distance
        else:
            raise ValueError("movement_direction must be a 1D or 2D array")

        new_positions = poses + movement_vector

        return new_positions
