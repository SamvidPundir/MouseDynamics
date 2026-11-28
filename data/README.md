# Data

The datasets are not included in this repository. They belong to their authors; obtain them from the sources below and place them as shown.

```
data/
├── phase1/                     Iliou et al. 2021, Phase 1
│   ├── annotations/
│   │   ├── humans_and_moderate_bots/{train,test}
│   │   └── humans_and_advanced_bots/{train,test}
│   └── data/mouse_movements/<group>/<session_id>/mouse_movements.json
├── phase2/                     Iliou et al. 2021, Phase 2
│   ├── annotations/
│   └── data/mouse_movements/{humans,bots}/...
├── DELBOT-Mouse/
│   └── dataset.tar.gz          from the DELBOT-Mouse repository (read directly, no unpacking)
├── Balabit/
│   ├── training_files/
│   └── test_files/
└── shenstatic/
    └── shen-static/data/
```

| Folder | Source | Used for |
|---|---|---|
| `phase1/`, `phase2/` | C. Iliou et al., *Digital Threats: Research and Practice* 2(3), 2021. Data available from the authors as described in the paper | web browsing humans and bots; Phase-2 for transfer only |
| `DELBOT-Mouse/` | https://github.com/chrisgdt/DELBOT-Mouse | circle-drawing task; 4 bot generators, 5 devices |
| `Balabit/` | https://github.com/balabit/Mouse-Dynamics-Challenge | extra human movement for the MoPE-Net motor prior |
| `shenstatic/` | Shen, Cai, Guan and Maxion, *Computers & Security* 45, 2014 | extra human movement for the MoPE-Net motor prior |

The loaders are in `src/dataset/`, `src/mope/data.py` and `scripts/gbm_pipeline.py`.
