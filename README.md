# rt-hmp-hri

Minimal runtime subset and `BaseProcessor` wrapper of **HRI** (*History Repeats Itself*) for the [**RT-HMP**](https://github.com/MichaelVanuzzo/rt-hmp) framework (`rt_hmp_utils`).

> **Note:** Training, dataset loaders, notebooks, and pretrained checkpoints from the upstream repository have been omitted here to keep this submodule lightweight for real-time inference. For the full upstream codebase, see [wei-mao-2019/HisRepItself](https://github.com/wei-mao-2019/HisRepItself).

## Overview

- **Wrapper class:** `real_time/hri_rt_processor.py` (`HriProcessor`)
- **Backbone:** `model/AttModel.py` (`AttModel` with DCT motion attention + GCN)
- **Representation:** 3D joint positions (`forward_kinematic_in_process() -> True` for SMPL), using `torch.compile` (`mode="reduce-overhead"`), pre-allocated GPU I/O tensors, and configurable pelvis root rotation (`set_apply_root_rotation`)
- **Default real-time setup (paper):** 50 input frames (2 s) → 25 predicted frames (1 s) at 25 fps

## Configuration & Pre-trained Weights

Configuration templates for AMASS (SMPL) are provided in `real_time/config_amass_25.yaml` (25 fps) and `real_time/config_amass_60.yaml` (60 fps). Update `ckpt` to point to the directory containing `ckpt_best.pth.tar`.

Pre-trained AMASS weights are **not** distributed via Git. Instructions to request access to the pre-trained weights used in the paper are provided in the main [**RT-HMP repository**](https://github.com/MichaelVanuzzo/rt-hmp).

## Credits & Original Papers

This repository contains code adapted from [wei-mao-2019/HisRepItself](https://github.com/wei-mao-2019/HisRepItself). Original acknowledgements include [3d-pose-baseline](https://github.com/una-dinosauria/3d-pose-baseline), [LearnTrajDep](https://github.com/wei-mao-2019/LearnTrajDep), and [human-motion-prediction](https://github.com/una-dinosauria/human-motion-prediction).

If you use HRI, please cite the original papers:

```bibtex
@inproceedings{mao2020history,
  title     = {History Repeats Itself: Human Motion Prediction via Motion Attention},
  author    = {Mao, Wei and Liu, Miaomiao and Salzmann, Mathieu},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  pages     = {474--489},
  year      = {2020}
}

@article{mao2021multi,
  title     = {Multi-level Motion Attention for Human Motion Prediction},
  author    = {Mao, Wei and Liu, Miaomiao and Salzmann, Mathieu and Li, Hongdong},
  journal   = {International Journal of Computer Vision},
  volume    = {129},
  number    = {9},
  pages     = {2513--2535},
  year      = {2021},
  publisher = {Springer}
}
```

## Citation (RT-HMP)

If you use this real-time integration or the RT-HMP framework, please also cite:

```bibtex
@article{vanuzzo2026rthmp,
  title   = {RT-HMP: A Modular and Extensible Framework for Real-Time Human Motion Prediction},
  author  = {Vanuzzo, Michael and Amadio, Fabio and Guidolin, Mattia and Ivaldi, Serena and Reggiani, Monica},
  journal = {IEEE Robotics and Automation Letters},
  volume  = {11},
  number  = {11},
  pages   = {13207--13214},
  month   = {nov},
  year    = {2026},
  doi     = {10.1109/LRA.2026.3737043}
}
```

## License

MIT License — see [LICENSE](LICENSE) (matching the upstream MIT license declaration by Wei Mao et al.; RT-HMP real-time wrapper extensions by Michael Vanuzzo).
