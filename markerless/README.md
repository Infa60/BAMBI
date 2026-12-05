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
N_WORKERS = 1         # processus paralleles par modele ("n_workers" par entree)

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

## Detecteur de personnes

Les modeles MMPose (RTMW, ViTPose...) detectent d'abord les personnes, puis estiment la
pose dans chaque boite. Le detecteur se choisit avec `DETECTOR` (bloc `__main__`,
surchargeable par entree de `MODELS` avec `"detector"`) :

| `DETECTOR` | AP COCO | Poids | Remarque |
|---|---|---|---|
| `rtmdet-m-person` | — | deja en cache | defaut ENABLE / MMPose, rapide |
| `rtmdet-x` | 52.6 | 377 Mo | meme famille, plus grand |
| `dino-r50` | 50.1 | 253 Mo | transformer (DINO), backbone ResNet-50 |
| `dino-swin-l` | 57.2 | 837 Mo | le plus precis, tres lent sans GPU |

Detecteurs mmdet entraines sur COCO, dont seule la classe « personne » est gardee. Les
poids sont telecharges au premier usage (cache torch). Sans effet pour les backends autres
que `mmpose` (un message le signale). Le detecteur utilise est ecrit dans `resume_pose.json`.

### Sapiens2 avec un de ces detecteurs

Sapiens2 n'a pas de detecteur propre : il relit, frame par frame, la boite de la personne
deja choisie (critere centre + suivi) dans le JSON d'un modele `mmpose` lance **avant lui**.
Pour donner a Sapiens2 les boites de DINO, on met donc RTMW avec ce detecteur juste avant :

```python
DETECTOR = "dino-swin-l"
MODELS = [
    {"backend": "mmpose", "pose_model": config.POSE_MODEL,
     "label": config.POSE_MODEL_LABEL, "env": "MMPose_PhD"},          # boites DINO
    {"backend": "sapiens2", "pose_model": config.SAPIENS2_0_4b_MODEL,
     "label": "sapiens2-0.4b", "env": "Sapiens2"},                    # relit ces boites
]
```

`"boxes_from": "<label>"` dans l'entree Sapiens2 choisit le modele dont lire les boites ;
par defaut, c'est le dernier modele `mmpose` de la liste. Si son JSON manque pour une
video, la video est ignoree avec un message (le modele n'est pas charge pour rien).

## Choix de la personne analysee

Le pipeline ENABLE garde la personne dont la boite est la plus grande. Ici, le choix se
regle avec `PERSON_SELECTION` (bloc `__main__`, surchargeable par entree de `MODELS` avec
`"selection": {...}`), sans modifier les fichiers ENABLE : l'adaptateur remplace la
fonction de selection a l'execution.

```python
PERSON_SELECTION = {
    "mode": "center",          # choix initial : "center" (defaut ici) ou "largest" (ENABLE)
    "min_area_ratio": 0.0,     # "center" : ignore les boites < cette fraction de la plus grande
    "track": True,             # suivre la personne choisie d'une frame a l'autre
    "track_min_iou": 0.3,      # recouvrement minimal avec la boite precedente
    "reacquire_after": 60,     # frames perdues avant de re-choisir (None = jamais)
}
```

- **center** : boite dont le centre est le plus proche du centre de l'image.
- **Suivi** : a partir de la premiere detection, on garde a chaque frame la boite qui
  recouvre le plus (IoU) celle de la frame precedente. Si aucune ne la recouvre assez, la
  frame est ecrite sans detection (`score: 0`) plutot que de basculer sur une autre
  personne. Apres `reacquire_after` frames perdues d'affilee, la personne est re-choisie
  par le critere initial.
- Le suivi est remis a zero a chaque video. Les reglages sont ecrits dans le JSON
  (`params.person_selection`, `params.person_tracking`) et dans `resume_pose.json`.
- MediaPipe (une seule personne) n'est pas concerne.

## Workers paralleles

`N_WORKERS = n` (ou `"n_workers": n` dans une entree de `MODELS`) repartit les videos d'un
modele entre n sous-processus du meme env : le worker i traite les videos i, i+n, i+2n...
Chaque worker charge son propre modele ; ses lignes sont prefixees `[Wi]` et la
progression s'affiche par paliers. Les bilans partiels (`resume_pose.w<i>.json`) sont
fusionnes dans `resume_pose.json` a la fin.

- En CPU, 2 workers suffisent en general (~1-2 Go de RAM par worker RTMW-x).
- Avec un GPU, ~3 Go de VRAM par worker RTMW-x ; le gain plafonne vers 3-4 workers.
- Une video n'est jamais decoupee : le gain n'existe qu'avec plusieurs videos.
- La reprise fonctionne pareil : chaque worker saute les videos dont le JSON existe.

## Lancement

```bash
python pose_estimation_dossier.py
python pose_estimation_dossier.py "<dossier_videos>" "<dossier_sortie>"   # surcharge INPUT/OUTPUT_DIR
```

Seuils, points ecrits et detecteurs : `config.py` du pipeline ENABLE (chemin dans
`WP3_POSE_DIR`, en tete du script). Extensions lues : mov, mp4, avi, mkv.
