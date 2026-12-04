# Bambi_script_markerless — pose estimation sur un dossier de videos

`pose_estimation_dossier.py` est un adaptateur du pipeline ENABLE
`wp3/batch_new_pose_estimation` (importe tel quel, rien n'est copie). Il prend un dossier
de videos et, pour chaque modele choisi, ecrit dans le dossier de sortie :

```
<sortie>/
└── <label>/                  un dossier par modele (ex. rtmw-x-wholebody, vitpose-h)
    ├── <video_id>.json       keypoints 2D (format du pipeline ENABLE, pixels image)
    ├── <video_id>_pose.mp4   video annotee
    └── resume_pose.json      bilan du modele (stats par video, echecs)
```

## Reglages (bloc `__main__` du script)

```python
INPUT_DIR = r"C:\chemin\vers\videos"
OUTPUT_DIR = r"C:\chemin\vers\sortie"
ANNOTATE = True       # ecrire la video annotee
OVERWRITE = False     # retraiter les videos deja faites (sinon reprise automatique)
RECURSIVE = False     # inclure les sous-dossiers (reproduits dans la sortie)

MODELS = [
    {"backend": "mmpose", "pose_model": config.POSE_MODEL,
     "label": config.POSE_MODEL_LABEL, "env": "MMPose_PhD"},
    # ... autres modeles en commentaire : decommenter ceux a utiliser
]
```

Comme dans le pipeline d'origine : les modeles tournent a la suite, `label` nomme le
dossier de sortie (deux modeles ne s'ecrasent jamais), `env` est l'env conda du modele
(sous-processus si different de l'env courant ; env introuvable -> modele saute).

Entrees pretes en commentaire : RTMW-x (defaut), RTMW-l, RTMPose-l, ViTPose-H, YOLO-Pose,
MediaPipe, OpenPose (BODY_25 et portage PyTorch), Sapiens, Sapiens2. Sapiens2 lit les
boites du JSON RTMW de la meme video : garder RTMW avant lui dans la liste.

## Lancement

```bash
python pose_estimation_dossier.py
python pose_estimation_dossier.py "<dossier_videos>" "<dossier_sortie>"   # surcharge INPUT/OUTPUT_DIR
```

Seuils, points ecrits et detecteurs : `config.py` du pipeline ENABLE (chemin dans
`WP3_POSE_DIR`, en tete du script). Extensions lues : mov, mp4, avi, mkv.
