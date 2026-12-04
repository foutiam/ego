# Third-party notices

The versioned integration provenance determines what this distribution can carry. The capture QR renderer is included under its accompanying MIT notice. First-party code is not covered by these third-party notices.

| Component | Source and use | Distribution |
| --- | --- | --- |
| QRCode for JavaScript | QR renderer for the local-network clock and calibration board | Included with its license |
| FoundationPose and FoundationStereo | NVIDIA research code for 02 and 1.5 depth/pose | Obtain separately from [FoundationPose](https://github.com/NVlabs/FoundationPose) and [FoundationStereo](https://github.com/NVlabs/FoundationStereo), and follow their terms |
| SAM 2.1 and Grounding DINO | Segmentation and image detection | Installed separately. Obtain checkpoints from [SAM 2](https://github.com/facebookresearch/sam2) and [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) |
| MoGe | Object perception | [Upstream MIT source](https://github.com/microsoft/MoGe). Install separately when selected |
| Point-to-Pose, SAM2-RT, TAPNet | Optional 1.5 reconstruction dependencies | See the environment setup and [Point-to-Pose](https://github.com/tzuyuan/point-to-pose), [SAM2-RT](https://github.com/Gy920/segment-anything-2-real-time), [TAPNet](https://github.com/google-deepmind/tapnet) |
| LightGlue and SuperPoint | 1.5 keypoint matching | Install from [upstream](https://github.com/cvg/LightGlue). Consult the separate SuperPoint license and install authorized weights locally |
| Hunyuan3D | Optional 1.5 adapter | Obtain from [upstream](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) on its own license terms |
| MANO | Optional hand model asset | Apply for permitted use through [MANO](https://mano.is.tue.mpg.de/) |
| QnBot SDK / Sim Console and MatrixHand app | Glove camera/EMF device integration | Obtain from the device vendor and configure the local executable |

Model and package versions are supplied as installation references. The shipping tree carries neither model weights nor vendor device runtimes.
