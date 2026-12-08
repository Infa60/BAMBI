# Bambi_script_markerless — pose estimation sur un dossier de videos

`pose_estimation_dossier.py` est un adaptateur du pipeline ENABLE
`wp3/batch_new_pose_estimation` (importe tel quel, rien n'est copie). Il prend un dossier
de videos et, pour chaque modele choisi, ecrit dans le dossier de sortie :

```
<sortie>/
├── _boites-<detecteur>/      boites du sujet par video (passe 1, voir BOXES)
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
MediaPipe, OpenPose (BODY_25 et portage PyTorch), Sapiens, Sapiens2. Sapiens2 n'a pas de
detecteur propre : il utilise les boites du sujet (voir `BOXES`).

## Detecteur de personnes

Les modeles MMPose (RTMW, ViTPose...) detectent d'abord les personnes, puis estiment la
pose dans chaque boite. Le detecteur se choisit avec `DETECTOR` (bloc `__main__`,
surchargeable par entree de `MODELS` avec `"detector"`) :

| `DETECTOR` | mAP COCO (80 classes) | Poids | Remarque |
|---|---|---|---|
| `rtmdet-m-person` | — (personne seule) | deja en cache | defaut ENABLE, specialise personne (COCO + Objects365), rapide |
| `rtmdet-x` | 52.6 | 377 Mo | generaliste, meme famille, plus grand |
| `dino-r50` | 50.1 | 253 Mo | generaliste, transformer (DINO), ResNet-50 |
| `dino-swin-l` | 57.2 | 837 Mo | generaliste, le meilleur sur COCO, le plus lent |
| `yolox-x-humanart` | — (61.3 sur Human-Art) | ~380 Mo | specialise humain : Human-Art (photos + dessins, sculptures), poses inhabituelles |

Le mAP COCO est une moyenne sur 80 classes : il ne dit pas lequel trouve le mieux les
personnes, encore moins des bebes. Choisir avec `comparer_detecteurs.py` sur ses propres
videos (voir plus bas).

Detecteurs mmdet entraines sur COCO, dont seule la classe « personne » est gardee. Les
poids sont telecharges au premier usage (cache torch). Sans effet pour les backends autres
que `mmpose` et de la passe de boites (`BOXES`). Le detecteur utilise est ecrit dans
`resume_pose.json`.

## Boites du sujet calculees avant la pose (`BOXES`)

Avec `BOXES["enabled"] = True` (defaut du bloc `__main__`), les modeles `mmpose` et
`sapiens2` tournent en deux passes. `DETECTOR` tourne d'abord seul sur toutes les frames
et toutes les boites sont gardees ; le choix de la boite du sujet depend de
`BOXES["strategy"]` :

- **`"frame"` (defaut)** : a chaque frame, la boite **la plus centrale** (centre le plus
  proche du centre de l'image, en gauche-droite et en haut-bas, chaque ecart rapporte a la
  largeur / hauteur de l'image ; la plus grande si `PERSON_SELECTION["mode"] = "largest"`).
  L'interpolation ne sert **que sur les frames ou aucune boite n'est detectee** (trou de
  <= `fill_gaps` frames, entre deux boites ; rien avant la premiere ni apres la derniere).
  Des qu'une boite existe, elle est prise, meme si ce n'est pas le bebe : la video annotee
  le montre. Les reglages `link_*`, `min_coverage`, `stitch_candidates` sont ignores.
- **`"video"`** : choix d'une piste sur toute la video, detaille ci-dessous.

Strategie `"video"` :

1. **Passe 1 : boites** (env `BOXES["env"]`, il faut mmdet). Les boites sont reliees en pistes
   (une piste = une personne : IoU >= `link_iou` et taille comparable, `max_area_change`).
   La piste du sujet est choisie **sur l'ensemble de la video** : celle dont le centre est
   le plus proche du centre de l'image en mediane (`PERSON_SELECTION["mode"] = "center"`),
   en gauche-droite et en haut-bas (chaque ecart rapporte a la largeur / hauteur de l'image).
   Une erreur a la premiere frame n'a donc plus d'effet. Les morceaux de la meme piste,
   coupee par une longue absence, sont recolles. Une personne qui passe devant (boite de
   taille differente) n'est jamais reprise.
2. **Gap filling** : un trou de detection du sujet de <= `fill_gaps` frames est comble par
   interpolation lineaire de la boite. Rien n'est invente avant la premiere ni apres la
   derniere detection.
3. **Passe 2 : pose** dans cette seule boite, frame par frame. Pour RTMW et ViTPose, le
   detecteur MMPose n'est pas charge. Sapiens2 lit ces boites directement : RTMW n'est
   plus necessaire avant lui.

```
<sortie>/_boites-<detecteur>/<video_id>.json
    snapshots[i] : bbox du sujet, bbox_source ("detected" / "interpolated" / null),
                   n_persons_detected
    detections   : toutes les boites de chaque frame (pour recalculer le choix)
    target       : pistes choisies, nb de frames detectees / interpolees / sans boite
```

Dans le JSON de pose, chaque frame porte `bbox_source` et `n_persons_detected`, et
`params.boxes` donne les reglages utilises.

```python
BOXES = {
    "enabled": True,
    "env": "MMPose_PhD",       # env de la passe 1
    "strategy": "frame",       # "frame" = plus centrale a chaque frame, "video" = piste
    "fill_gaps": 30,           # trou comble si <= 30 frames (0 = aucun, None = sans limite)
    # reglages suivants : strategie "video" seulement
    "link_iou": 0.3,           # meme personne d'une frame a l'autre si IoU >= 0.3...
    "max_area_change": 2.0,    # ... et aires dans un rapport <= 2
    "link_max_gap": 30,        # une piste survit a 30 frames sans boite
    "min_coverage": 0.1,       # candidate si presente sur >= 10 % des frames avec quelqu'un
}
```

- **Reprise** : modifier un reglage de `BOXES` (sauf `env`) ne relance pas la detection.
  Le choix du sujet est recalcule a partir des detections enregistrees, puis seules les
  videos dont les boites ont change sont retraitees. Changer de `DETECTOR` cree un autre
  dossier `_boites-<detecteur>`.
- **Frames sans boite** : une frame reste sans boite si le trou depasse `fill_gaps` ou
  si elle est avant la premiere ou apres la derniere detection. Elle est alors ecrite sans
  detection (`score: 0`).
- **Autres backends** : YOLO, OpenPose, MediaPipe et Sapiens 1 gardent leur propre
  detection, avec le choix frame par frame ci-dessous.
- **Desactiver** : avec `BOXES["enabled"] = False`, on revient au choix frame par frame.
  Sapiens2 relit alors les boites du JSON d'un modele `mmpose` place avant lui
  (`"boxes_from": "<label>"`, par defaut le dernier modele `mmpose` de la liste).

## Choix de la personne analysee (frame par frame)

Utilise quand `BOXES` est desactive, et pour les backends sans boites imposees. Avec
`BOXES`, seul `"mode"` sert (critere du choix de la piste). Le pipeline ENABLE garde la personne dont la boite est la plus grande. Ici, le choix se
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

- **center** : boite dont le centre est le plus proche du centre de l'image, horizontalement
  et verticalement ; chaque ecart est rapporte a la largeur / hauteur de l'image, donc 10 %
  de decalage compte pareil dans les deux sens, quel que soit le format de la video.
- **Suivi** : a partir de la premiere detection, on garde a chaque frame la boite qui
  recouvre le plus (IoU) celle de la frame precedente. Si aucune ne la recouvre assez, la
  frame est ecrite sans detection (`score: 0`) plutot que de basculer sur une autre
  personne. Apres `reacquire_after` frames perdues d'affilee, la personne est re-choisie
  par le critere initial.
- Le suivi est remis a zero a chaque video. Les reglages sont ecrits dans le JSON
  (`params.person_selection`, `params.person_tracking`) et dans `resume_pose.json`.
- MediaPipe (une seule personne) n'est pas concerne.

## Video annotee et filtre des points

Le dessin d'ENABLE est remplace a l'execution, pour verifier le choix de la boite :

- **Boite verte** : le sujet, sur lequel la pose est estimee. Le mot « interpolee » est
  ajoute si la boite vient du gap filling.
- **Boites jaunes, avec leur score** : toutes les autres personnes detectees. Elles sont
  affichees meme quand le sujet n'est pas trouve.
- **Ligne d'etat, en haut a gauche** : « Sujet : detecte » (vert), « boite interpolee »
  (orange) ou « NON TROUVE » (rouge). « Personnes » donne le nombre de boites detectees.

Pour lire la video :
- **Sujet NON TROUVE sans aucune boite jaune** : le detecteur n'a trouve personne.
- **Sujet NON TROUVE avec une boite jaune sur le bebe** : mauvais choix ou mauvais suivi.
- **Boite verte sur quelqu'un d'autre** : mauvais choix de piste.

Avec `BOXES`, les boites jaunes sont toutes les detections de la passe 1. En choix frame
par frame, ce sont celles du detecteur MMPose. Attention : quand celui-ci ne trouve
personne, il prend l'image entiere comme boite.

**Filtre anti-saut desactive** : ENABLE retire un point qui bouge de plus de 25 % de la
boite entre deux frames (`MAX_JOINT_JUMP_RATIO`). Apres une mauvaise boite, ce filtre
pouvait bloquer tous les points de la bonne boite jusqu'a la prochaine frame vide.
L'adaptateur le desactive (`max_joint_jump_ratio: null` dans le JSON) sans modifier
`config.py`. Les points sont ecrits tels que le modele les donne (seul le seuil de
confiance `MIN_CONF` s'applique). Le filtrage se fait ensuite au post-traitement.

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

## Comparer les detecteurs sur ses videos

Fait pour tourner en batch la nuit (env `MMPose_PhD`, depuis ce dossier) : chaque
detecteur passe sur toutes les frames de toutes les videos, puis le bilan est affiche.

```bash
python comparer_detecteurs.py "<dossier_videos>" --sortie "<dossier_bilan>"
python comparer_detecteurs.py "<dossier_videos>" --detecteurs rtmdet-m-person dino-swin-l
python comparer_detecteurs.py "<dossier_videos>" --frames 300    # 300 frames par video
```

Le bilan contient :
1. le total par detecteur : % de frames avec une personne selon le seuil (0.05 a 0.5), score
   median, frames sauvees ou perdues par rapport a `rtmdet-m-person`, temps par frame, et
   nombre de videos a moins de 50 % ;
2. le detail par video, au seuil `BBOX_THR`, avec le meilleur detecteur marque ;
3. les classes vues a la place d'une personne (« teddy bear », « bed »...) ;
4. le verdict : le classement et la valeur de `DETECTOR` a mettre dans le script.

Il est ecrit dans `<sortie>/comparaison_detecteurs.txt` (et `.json` pour les chiffres) ;
`<sortie>` vaut par defaut `S:\KLab\#SHARE\RESEARCH\BAMBI\Data\Kinematic analysis\Test_detecteur`
(constante `OUTPUT_DIR` en tete du script, ou `--sortie`). Le bilan est mis
a jour apres chaque detecteur : si la nuit est interrompue, les detecteurs deja passes sont
gardes. Un detecteur en echec (ex. telechargement) est saute.

## Lancement

```bash
python pose_estimation_dossier.py
python pose_estimation_dossier.py "<dossier_videos>" "<dossier_sortie>"   # surcharge INPUT/OUTPUT_DIR
```

Seuils, points ecrits et detecteurs : `config.py` du pipeline ENABLE (chemin dans
`WP3_POSE_DIR`, en tete du script). Extensions lues : mov, mp4, avi, mkv.
