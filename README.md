# AuxGeoWAM: Auxiliary Geometry Denoising for World Action Models

**AuxGeoWAM uses 3D geometry during training without requiring depth at inference.**
An auxiliary diffusion transformer learns to denoise current and future XYZ point maps from video features.
The video and action streams never read geometry tokens, so we can remove the geometry branch at deployment without changing the policy's inputs or inference procedure.

## Release Status

- ✅ [Paper on arXiv](https://arxiv.org/abs/2612.21728)
- ⏳ Inference code
- ⏳ Model checkpoints
- ⏳ Training data

## Citation

```bibtex
@article{feng2026auxgeowam,
  title   = {{AuxGeoWAM}: Auxiliary Geometry Denoising for World Action Models},
  author  = {Feng, ZhiYuan and Liu, Zhenhua and Deng, Yu and Xiang, Jianfeng
             and Xu, Sicheng and Li, Qixiu and Ye, Sen and Yuan, Chengbo
             and Lv, Zelong and Luo, Lin and Yang, Jiaolong and Guo, Baining},
  journal = {arXiv preprint arXiv:2612.21728},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.21728}
}
```
