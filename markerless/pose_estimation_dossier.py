"""Estimation de pose 2D sur un dossier de videos (projet BAMBI).

Adaptateur du pipeline ENABLE `wp3/batch_new_pose_estimation` : au lieu de
parcourir l'arborescence participant/visite/tache, il prend un simple dossier
de videos. Comme dans le pipeline d'origine, les modeles se choisissent dans la
liste MODELS du bloc __main__ ; ils tournent a la suite et chacun ecrit dans le
dossier de son label :

    <sortie>/<label>/<video_id>.json        keypoints 2D (format du pipeline ENABLE)
    <sortie>/<label>/<video_id>_pose.mp4    video annotee
    <sortie>/<label>/resume_pose.json       bilan du modele (stats, echecs)

Le code d'inference n'est pas copie : il est importe depuis WP3_POSE_DIR.

Utilisation : regler INPUT_DIR / OUTPUT_DIR / MODELS dans le bloc __main__ puis

    python pose_estimation_dossier.py
    python pose_estimation_dossier.py <dossier_videos> <dossier_sortie>   (surcharge)

Le script peut etre lance depuis n'importe quel env conda : chaque modele est
execute dans son "env" (sous-processus si different de l'env courant).
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import traceback

# Dossier du pipeline ENABLE (contient config.py, backends/, pose2d/...)
WP3_POSE_DIR = os.environ.get(
    "WP3_POSE_DIR",
    r"C:\Users\bourgema\Documents\wp3"
    r"\batch_new_pose_estimation",
)
if not os.path.isfile(os.path.join(WP3_POSE_DIR, "config.py")):
    raise SystemExit(f"### [ARRET] pipeline introuvable : {WP3_POSE_DIR}\n"
                     f"###         (constante ou variable d'env WP3_POSE_DIR)")
sys.path.insert(0, WP3_POSE_DIR)

import config  # noqa: E402  (config du pipeline ENABLE : modeles, seuils, squelettes)

VIDEO_EXTENSIONS = ("mov", "mp4", "avi", "mkv")
ANNOTATED_SUFFIX = "_pose"


# ==========================================
# VIDEOS ET CHEMINS
# ==========================================

def list_videos(input_dir, recursive=False):
    """Chemins des videos du dossier (sous-dossiers inclus si recursive)."""
    found = []
    for root, dirs, files in os.walk(input_dir):
        dirs.sort()
        for name in sorted(files):
            stem, _, ext = name.rpartition(".")
            if (ext.lower() in VIDEO_EXTENSIONS and not name.startswith("._")
                    and not stem.endswith(".part")):
                found.append(os.path.join(root, name))
        if not recursive:
            break
    return found


def output_paths(video_path, input_dir, output_dir, model_folder):
    """JSON et video annotee d'une video pour un modele.

    <sortie>/<label>/<sous-dossiers d'entree>/<video_id>.json
    """
    rel_dir = os.path.relpath(os.path.dirname(video_path), input_dir)
    out_dir = os.path.normpath(os.path.join(output_dir, model_folder, rel_dir))
    video_id = os.path.splitext(os.path.basename(video_path))[0]
    return (os.path.join(out_dir, f"{video_id}.json"),
            os.path.join(out_dir, f"{video_id}{ANNOTATED_SUFFIX}.{config.OUTPUT_VIDEO_EXT}"))


# ==========================================
# DETECTEUR DE PERSONNES (backend mmpose)
# ==========================================
# Le pipeline ENABLE utilise le detecteur par defaut de MMPose (RTMDet-m
# "person"). Les autres sont des detecteurs mmdet COCO (80 classes) dont on
# garde la classe 0 (personne). Poids telecharges au premier usage dans le
# cache torch (~/.cache/torch/hub/checkpoints).
#   nom -> (config relative a mmdet/.mim/configs, poids, classes gardees, mAP COCO 80 classes)
DETECTORS = {
    "rtmdet-m-person": None,   # defaut ENABLE / MMPose
    "rtmdet-x": (
        "rtmdet/rtmdet_x_8xb32-300e_coco.py",
        "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_x_8xb32-300e_coco/"
        "rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth",
        (0,), 52.6),
    "dino-r50": (
        "dino/dino-4scale_r50_improved_8xb2-12e_coco.py",
        "https://download.openmmlab.com/mmdetection/v3.0/dino/"
        "dino-4scale_r50_improved_8xb2-12e_coco/"
        "dino-4scale_r50_improved_8xb2-12e_coco_20230818_162607-6f47a913.pth",
        (0,), 50.1),
    "dino-swin-l": (
        "dino/dino-5scale_swin-l_8xb2-12e_coco.py",
        "https://download.openmmlab.com/mmdetection/v3.0/dino/"
        "dino-5scale_swin-l_8xb2-12e_coco/"
        "dino-5scale_swin-l_8xb2-12e_coco_20230228_072924-a654145f.pth",
        (0,), 57.2),
    # YOLOX-x entraine sur Human-Art (MMPose / RTMPose) : humains reels et
    # representes (dessins, sculptures...), poses et apparences inhabituelles.
    # Pour l'inference, la config Human-Art d'origine est identique a celle de
    # YOLOX-x COCO de mmdet (meme reseau, tete 80 classes, meme pre-traitement) :
    # on la reutilise avec les poids Human-Art. AP 61.3 sur Human-Art (pas COCO).
    "yolox-x-humanart": (
        "yolox/yolox_x_8xb8-300e_coco.py",
        "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
        "yolox_x_8xb8-300e_humanart-a39d44ed.pth",
        (0,), None),
}
DEFAULT_DETECTOR = "rtmdet-m-person"


def load_mmpose_with_detector(pose_model_name, detector):
    """Backend MMPose ENABLE dont le detecteur est remplace par `detector`.

    Construit le MMPoseInferencer directement (le backend ENABLE ne transmet
    pas les poids ni la classe du detecteur) ; le reste du backend (infer) est
    celui d'ENABLE.
    """
    from backends.loading import describe_hardware
    from backends.mmpose_backend import MMPoseBackend
    from mmengine.utils import get_installed_path
    from mmpose.apis import MMPoseInferencer

    det_config, det_weights, cat_ids, _ = DETECTORS[detector]
    det_config = os.path.join(get_installed_path("mmdet"), ".mim", "configs", det_config)
    if not os.path.isfile(det_config):
        raise FileNotFoundError(f"config du detecteur introuvable : {det_config}")

    describe_hardware()
    print(f"### Chargement du modele de pose : {pose_model_name}")
    print(f"###   detecteur : {detector} ({os.path.basename(det_config)})")
    backend = MMPoseBackend.__new__(MMPoseBackend)
    backend.pose_model = pose_model_name
    kwargs = dict(pose2d=pose_model_name, det_model=det_config, det_weights=det_weights,
                  det_cat_ids=cat_ids)
    if config.DEVICE:
        kwargs["device"] = config.DEVICE
    backend.inferencer = MMPoseInferencer(**kwargs)
    backend._report_device()
    return backend


def reference_label_of(model):
    """Label du modele dont l'entree reutilise les boites (Sapiens2), sinon None.

    "boxes_from" de l'entree, sinon SAPIENS2_DETECTOR = "json:<label>" de config.py.
    """
    if model.get("backend", config.BACKEND) != "sapiens2":
        return None
    if model.get("boxes_from"):
        return model["boxes_from"]
    spec = str(config.SAPIENS2_DETECTOR or "")
    return spec[5:] if spec.lower().startswith("json:") else None


def load_model_entry(backend, pose_model_name, detector, boxes_from=None):
    """Charge le modele 2D d'une entree de MODELS (detecteur eventuel inclus)."""
    from backends.loading import load_pose_model

    if backend == "sapiens2":
        # Pas de detecteur propre : boites lues dans le JSON d'un autre modele
        from backends.sapiens2_backend import Sapiens2Backend

        return Sapiens2Backend(model_id=pose_model_name,
                               detector=f"json:{boxes_from}" if boxes_from else None)
    if detector in (None, DEFAULT_DETECTOR):
        return load_pose_model(pose_model_name, backend=backend)
    if backend != "mmpose":
        print(f"### [ATTENTION] detecteur '{detector}' ignore : seul le backend mmpose "
              f"le prend en charge (backend '{backend}').")
        return load_pose_model(pose_model_name, backend=backend)
    return load_mmpose_with_detector(pose_model_name, detector)


# ==========================================
# SELECTION DE LA PERSONNE
# ==========================================
# Le pipeline ENABLE garde la personne dont la boite est la plus grande
# (pose2d.inference.select_patient). Pour "center", l'adaptateur remplace a
# l'execution la fonction utilisee par pose2d.extractor, sans modifier les
# fichiers ENABLE : on garde la personne dont le centre de boite est le plus
# proche du centre de l'image.

PERSON_SELECTIONS = ("largest", "center")

# Reglages par defaut (cles = arguments de install_person_selection)
DEFAULT_SELECTION = {"mode": "largest", "min_area_ratio": 0.0, "track": False,
                     "track_min_iou": 0.3, "reacquire_after": 60}

# Etat de la video en cours (remis a zero par reset_person_tracking)
_state = {"hw": None, "ref_box": None, "lost": 0}


def reset_person_tracking():
    """A appeler avant chaque video : oublie la personne suivie."""
    _state.update(hw=None, ref_box=None, lost=0)


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union > 0 else 0.0


def center_distance(box, width, height):
    """Distance du centre de la boite au centre de l'image, en gauche-droite ET
    en haut-bas, chaque axe rapporte a la taille de l'image (0 = au centre,
    0.5 = au bord sur un axe) : un decalage de 10 % de la largeur compte autant
    qu'un decalage de 10 % de la hauteur, quel que soit le format de la video."""
    import math
    dx = ((box[0] + box[2]) / 2 - width / 2) / (width or 1)
    dy = ((box[1] + box[3]) / 2 - height / 2) / (height or 1)
    return math.hypot(dx, dy)


def install_person_selection(mode, min_area_ratio=0.0, track=True, track_min_iou=0.3,
                             reacquire_after=60):
    """Installe le choix de la personne dans pose2d.extractor.

    mode : critere de choix initial, "largest" (comportement ENABLE) ou
    "center" (centre de boite le plus proche du centre de l'image).
    min_area_ratio : avec "center", ignore les boites plus petites que cette
    fraction de la plus grande (0 = aucune exclusion).
    track : une fois la personne choisie, garder a chaque frame la boite qui
    recouvre le plus (IoU) celle de la frame precedente. Si aucune boite n'a
    un IoU >= track_min_iou, la frame est sans detection (pas de bascule sur
    une autre personne). Apres `reacquire_after` frames perdues d'affilee, la
    personne est re-choisie par le critere initial (None = jamais).
    """
    import numpy as np
    import pose2d.extractor as extractor
    from pose2d import inference

    if mode not in PERSON_SELECTIONS:
        raise ValueError(f"PERSON_SELECTION inconnu : {mode!r} (attendu {PERSON_SELECTIONS})")

    # Remise a l'etat ENABLE
    extractor.select_patient = inference.select_patient
    extractor.infer_frame = inference.infer_frame
    reset_person_tracking()
    if mode == "largest" and not track:
        return

    def infer_frame_recording_shape(frame, pose_model, *args, **kwargs):
        _state["hw"] = frame.shape[:2]
        return inference.infer_frame(frame, pose_model, *args, **kwargs)

    def initial_choice(boxes):
        areas = np.array([inference.bbox_area(b) for b in boxes])
        if mode == "largest" or _state["hw"] is None:
            return int(np.argmax(areas))
        height, width = _state["hw"]
        candidates = np.flatnonzero(areas >= min_area_ratio * areas.max())
        dist = [center_distance(boxes[i], width, height) for i in candidates]
        return int(candidates[int(np.argmin(dist))])

    def select(predictions):
        if not predictions:
            if track and _state["ref_box"] is not None:
                _state["lost"] += 1
            return None, None, 0
        boxes = [inference._as_bbox(p) for p in predictions]

        can_reacquire = reacquire_after is not None and _state["lost"] >= reacquire_after
        if not track or _state["ref_box"] is None or can_reacquire:
            best = initial_choice(boxes)
        else:
            overlaps = [_iou(_state["ref_box"], b) for b in boxes]
            best = int(np.argmax(overlaps))
            if overlaps[best] < track_min_iou:   # personne suivie absente : pas de bascule
                _state["lost"] += 1
                return None, None, len(predictions)

        _state["ref_box"], _state["lost"] = boxes[best], 0
        return predictions[best], boxes[best], len(predictions)

    extractor.infer_frame = infer_frame_recording_shape
    extractor.select_patient = select


def tag_person_selection(json_path, mode, min_area_ratio, track, track_min_iou,
                         reacquire_after):
    """Ecrit les parametres de selection dans le JSON (ENABLE ecrit "largest_bbox")."""
    if (mode == "largest" and not track) or not os.path.exists(json_path):
        return
    with open(json_path) as f:
        payload = json.load(f)
    params = payload.setdefault("params", {})
    params["person_selection"] = ("closest_to_image_center" if mode == "center"
                                  else "largest_bbox")
    params["person_selection_min_area_ratio"] = min_area_ratio
    params["person_tracking"] = ({"min_iou": track_min_iou,
                                  "reacquire_after_frames": reacquire_after}
                                 if track else None)
    with open(json_path, "w") as f:
        json.dump(payload, f)


# ==========================================
# BOITES CALCULEES SUR TOUTE LA VIDEO (2 passes)
# ==========================================
# Passe 1 (env mmdet) : le detecteur tourne seul sur toutes les frames ; toutes
# les boites sont gardees. Strategie "frame" (defaut) : a chaque frame, la boite
# la plus centrale ; les frames sans aucune detection sont comblees par
# interpolation. Strategie "video" : boites reliees en pistes, piste du sujet
# choisie sur toute la video, trous de cette piste interpoles.
# Resultat : <sortie>/_boites-<detecteur>/<id>.json
# Passe 2 : les modeles de pose (mmpose, sapiens2) estiment la pose uniquement
# dans ces boites ; aucune autre personne n'est jamais traitee.

BOX_BACKENDS = ("mmpose", "sapiens2")   # modeles top-down pouvant recevoir les boites

# Reglages par defaut (cles de BOXES dans le bloc __main__)
DEFAULT_BOXES = {"enabled": False, "env": "MMPose_PhD", "strategy": "frame", "fill_gaps": 30,
                 "link_iou": 0.3, "link_max_gap": 30, "max_area_change": 2.0,
                 "min_coverage": 0.1, "stitch_candidates": True}
# strategy : "frame" = a chaque frame, la boite la plus centrale (ou la plus
#            grande en mode "largest") ; interpolation seulement sur les frames
#            sans AUCUNE boite detectee.
#            "video" = piste du sujet choisie sur toute la video (link_*,
#            min_coverage, stitch_candidates ne servent qu'a ce mode).
BOX_STRATEGIES = ("frame", "video")
# Reglages qui ne changent que le choix de piste (recalcul sans redetection)
_TRACK_KEYS = ("strategy", "fill_gaps", "link_iou", "link_max_gap", "max_area_change",
               "min_coverage", "stitch_candidates")


def boxes_label(detector):
    return f"_boites-{detector}"


def detector_spec(detector):
    """(config, poids, classes) mmdet d'un detecteur de DETECTORS."""
    if DETECTORS.get(detector) is None:   # defaut MMPose (RTMDet-m personne)
        from mmpose.apis.inferencers.utils.default_det_models import default_det_models

        spec = default_det_models["human"]
        return spec["model"], spec["weights"], tuple(spec["cat_ids"])
    from mmengine.utils import get_installed_path

    det_config, det_weights, cat_ids, _ = DETECTORS[detector]
    return (os.path.join(get_installed_path("mmdet"), ".mim", "configs", det_config),
            det_weights, cat_ids)


def _nms(dets, thr):
    """NMS glouton sur [[x1, y1, x2, y2, score], ...] ; indices gardes."""
    order = sorted(range(len(dets)), key=lambda i: -dets[i][4])
    keep = []
    for i in order:
        if all(_iou(dets[i], dets[k]) <= thr for k in keep):
            keep.append(i)
    return keep


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _similar(a, b, min_iou, max_area_change):
    """Meme personne ? recouvrement suffisant et taille comparable."""
    area_a, area_b = _area(a), _area(b)
    if area_a <= 0 or area_b <= 0:
        return False
    ratio = max(area_a, area_b) / min(area_a, area_b)
    return ratio <= max_area_change and _iou(a, b) >= min_iou


def link_tracks(detections, link_iou=0.3, link_max_gap=30, max_area_change=2.0):
    """Relie les boites frame a frame en pistes.

    detections : par frame, liste de [x1, y1, x2, y2, score].
    Retourne une liste de pistes {frame_index: boite}. Une boite prolonge la
    piste dont la derniere boite (vue il y a <= link_max_gap frames) lui
    ressemble le plus (IoU >= link_iou, aire dans un rapport <= max_area_change).
    """
    tracks = []      # dicts {frame: box}
    last = []        # (frame, box) de la derniere boite de chaque piste
    for f, dets in enumerate(detections):
        pairs = []
        for t, (lf, lb) in enumerate(last):
            if f - lf - 1 > link_max_gap:
                continue
            for d, box in enumerate(dets):
                if _similar(lb, box, link_iou, max_area_change):
                    pairs.append((_iou(lb, box), t, d))
        used_t, used_d = set(), set()
        for _, t, d in sorted(pairs, reverse=True):
            if t in used_t or d in used_d:
                continue
            used_t.add(t)
            used_d.add(d)
            tracks[t][f] = list(dets[d][:4])
            last[t] = (f, dets[d][:4])
        for d, box in enumerate(dets):
            if d not in used_d:
                tracks.append({f: list(box[:4])})
                last.append((f, box[:4]))
    return tracks


def _median_box(track):
    import numpy as np

    return list(np.median(np.array(list(track.values())), axis=0))


def _interpolate_gaps(boxes, sources, fill_gaps, only=None):
    """Comble par interpolation lineaire les trous de <= fill_gaps frames entre
    deux boites connues (None = sans limite, 0 = aucun). only(f) : si donne,
    un trou n'est comble que si toutes ses frames le permettent."""
    known = [f for f, b in enumerate(boxes) if b is not None]
    for a, b in zip(known, known[1:]):
        gap = b - a - 1
        if gap <= 0 or (fill_gaps is not None and gap > fill_gaps):
            continue
        if only is not None and not all(only(f) for f in range(a + 1, b)):
            continue
        for f in range(a + 1, b):
            w = (f - a) / (b - a)
            boxes[f] = [(1 - w) * u + w * v for u, v in zip(boxes[a], boxes[b])]
            sources[f] = "interpolated"


def choose_per_frame(detections, width, height, mode="center", min_area_ratio=0.0,
                     fill_gaps=30):
    """A chaque frame, la boite la plus centrale (mode "center" : centre le plus
    proche du centre de l'image, en x et en y) ou la plus grande ("largest").
    min_area_ratio : ignore les boites plus petites que cette fraction de la plus
    grande de la frame. Interpolation seulement sur les frames ou AUCUNE boite
    n'est detectee (trous de <= fill_gaps frames, entre deux boites)."""
    n_frames = len(detections)
    boxes = [None] * n_frames
    sources = [None] * n_frames
    for f, dets in enumerate(detections):
        if not dets:
            continue
        areas = [_area(d) for d in dets]
        if mode == "largest":
            best = max(range(len(dets)), key=lambda i: areas[i])
        else:
            keep = [i for i in range(len(dets)) if areas[i] >= min_area_ratio * max(areas)]
            best = min(keep, key=lambda i: center_distance(dets[i], width, height))
        boxes[f], sources[f] = list(dets[best][:4]), "detected"
    _interpolate_gaps(boxes, sources, fill_gaps, only=lambda f: not detections[f])
    info = {"strategy": "frame",
            "n_detected": sum(s == "detected" for s in sources),
            "n_interpolated": sum(s == "interpolated" for s in sources),
            "n_missing": sum(s is None for s in sources)}
    return boxes, sources, info


def choose_target(detections, width, height, mode="center", min_area_ratio=0.0,
                  link_iou=0.3, link_max_gap=30, max_area_change=2.0, min_coverage=0.1,
                  fill_gaps=30, stitch_candidates=True, strategy="frame", **_):
    """Boite du sujet a chaque frame.

    strategy "frame" : voir choose_per_frame (boite la plus centrale a chaque
    frame). strategy "video" : piste choisie sur toute la video, ci-dessous.

    1. pistes (link_tracks) ;
    2. pistes candidates : presentes sur >= min_coverage des frames ou une
       personne est detectee (toutes s'il n'y en a aucune) ;
    3. sujet = piste la plus centrale (distance mediane de son centre au centre
       de l'image, mode "center") ou la plus grande (aire mediane, "largest") ;
    4. les autres morceaux de la meme personne (piste coupee par une longue
       absence) sont recolles : pas de frame en commun avec le sujet, et boite
       semblable a la boite du sujet la plus proche dans le temps ;
    4b. stitch_candidates : les autres pistes candidates (longues), de la plus
       centrale a la moins centrale, sont ajoutees si elles sont avant le
       debut ou apres la fin des frames deja retenues (<= 5 % de leurs frames
       dans cet intervalle). Couvre un sujet dont la boite change brusquement (bebe
       deplace, camera recadree) ; une personne presente EN MEME TEMPS que le
       sujet n'est jamais ajoutee ;
    5. trous de <= fill_gaps frames combles par interpolation lineaire
       (None = sans limite, 0 = aucun) ; avant la premiere et apres la derniere
       boite, rien n'est invente.

    Retourne (boites par frame ou None, source par frame, infos).
    """
    import numpy as np

    if strategy not in BOX_STRATEGIES:
        raise ValueError(f"BOXES['strategy'] inconnu : {strategy!r} (attendu {BOX_STRATEGIES})")
    if strategy == "frame":
        return choose_per_frame(detections, width, height, mode, min_area_ratio, fill_gaps)

    n_frames = len(detections)
    tracks = link_tracks(detections, link_iou, link_max_gap, max_area_change)
    info = {"n_tracks": len(tracks), "chosen_tracks": []}
    boxes = [None] * n_frames
    sources = [None] * n_frames
    if not tracks:
        info.update(n_detected=0, n_interpolated=0, n_missing=n_frames)
        return boxes, sources, info

    n_with_person = sum(1 for d in detections if d) or 1
    candidates = [t for t in tracks if len(t) >= min_coverage * n_with_person] or tracks
    medians = [_median_box(t) for t in candidates]
    areas = [_area(m) for m in medians]
    if mode == "largest":
        main = int(np.argmax(areas))
    else:
        scores = []
        for t, area in zip(candidates, areas):
            if area < min_area_ratio * max(areas):
                scores.append(np.inf)
                continue
            dist = [center_distance(b, width, height) for b in t.values()]
            scores.append(float(np.median(dist)))
        main = int(np.argmin(scores))
    order = (list(np.argsort([-a for a in areas])) if mode == "largest"
             else list(np.argsort(scores)))

    chosen = dict(candidates[main])
    info["chosen_tracks"].append(_track_info(candidates[main], n_frames))

    # Recollage des morceaux de la meme personne
    for t in sorted((t for t in tracks if t is not candidates[main]), key=len, reverse=True):
        if any(f in chosen for f in t):
            continue
        known = sorted(chosen)
        first, last_f = min(t), max(t)
        before = [f for f in known if f < first]
        after = [f for f in known if f > last_f]
        ok = ((before and _similar(chosen[before[-1]], t[first], link_iou, max_area_change))
              or (after and _similar(chosen[after[0]], t[last_f], link_iou, max_area_change)))
        if ok:
            chosen.update(t)
            info["chosen_tracks"].append(_track_info(t, n_frames))

    # Autres pistes longues, sans chevauchement avec le sujet
    if stitch_candidates:
        used = {id(candidates[main])}
        for i in order:
            t = candidates[i]
            if id(t) in used or (mode != "largest" and not np.isfinite(scores[i])):
                continue
            # seulement avant le debut ou apres la fin du sujet deja retenu :
            # une piste au milieu (ex. adulte devant le bebe non detecte) est exclue
            lo, hi = min(chosen), max(chosen)
            if sum(lo <= f <= hi for f in t) <= 0.05 * len(t):
                chosen.update({f: b for f, b in t.items() if f not in chosen})
                info["chosen_tracks"].append(_track_info(t, n_frames))
                used.add(id(t))

    for f, box in chosen.items():
        boxes[f], sources[f] = box, "detected"

    # Interpolation des trous
    _interpolate_gaps(boxes, sources, fill_gaps)

    info.update(n_detected=sum(s == "detected" for s in sources),
                n_interpolated=sum(s == "interpolated" for s in sources),
                n_missing=sum(s is None for s in sources))
    return boxes, sources, info


def _track_info(track, n_frames):
    return {"first_frame": min(track), "last_frame": max(track), "n_frames": len(track),
            "coverage": round(len(track) / n_frames, 4) if n_frames else 0,
            "median_box": [round(float(v), 1) for v in _median_box(track)]}


def build_boxes_payload(base, detections, selection, boxes_cfg):
    """Choix du sujet + JSON de boites (format lu par Sapiens2 : snapshots[].bbox)."""
    params = {k: boxes_cfg[k] for k in _TRACK_KEYS}
    params.update(mode=selection["mode"], min_area_ratio=selection["min_area_ratio"])
    # Mesure du "central" (change => choix recalcule depuis les detections stockees)
    params["center_metric"] = "xy_normalise_par_taille_image"
    boxes, sources, info = choose_target(detections, base["screen_width"],
                                         base["screen_height"], **params)
    snapshots = [{"frame_index": f,
                  "bbox": [round(float(v), 2) for v in box] if box else None,
                  "bbox_source": src, "n_persons_detected": len(detections[f])}
                 for f, (box, src) in enumerate(zip(boxes, sources))]
    return dict(base, params=params, target=info, snapshots=snapshots,
                detections=detections)


def process_boxes(model, input_dir, output_dir, overwrite=False, recursive=False,
                  shard=None, selection=None, boxes_cfg=None):
    """Passe 1 : detection sur toutes les frames + choix du sujet, par video."""
    import cv2
    import numpy as np
    from mmdet.apis import DetInferencer
    from pose2d.extractor import _clahe, _progress

    selection = dict(DEFAULT_SELECTION, **(selection or {}))
    boxes_cfg = dict(DEFAULT_BOXES, **(boxes_cfg or {}))
    detector, label = model["detector"], model["label"]
    prefix = _log_prefix()

    videos = list_videos(input_dir, recursive)
    if shard:
        videos = videos[shard[0]::shard[1]]
    print(f"### {prefix}{len(videos)} video(s) : boites du sujet ({detector})")

    inferencer, cat_ids = None, None
    results = []
    for idx, video_path in enumerate(videos, start=1):
        json_path = output_paths(video_path, input_dir, output_dir, label)[0]
        header = f"{prefix}[{idx}/{len(videos)}] {os.path.relpath(video_path, input_dir)}"
        started = time.time()
        try:
            if os.path.exists(json_path) and not overwrite:
                with open(json_path) as f:
                    old = json.load(f)
                new = build_boxes_payload(
                    {k: v for k, v in old.items()
                     if k not in ("params", "target", "snapshots", "detections")},
                    old["detections"], selection, boxes_cfg)
                if new["params"] == old.get("params"):
                    print(f"### {header} -> DEJA TRAITE")
                    results.append({"video": video_path, "json": json_path,
                                    "status": "skipped"})
                    continue
                print(f"### {header} -> reglages changes : nouveau choix du sujet "
                      f"(detections reutilisees)")
                payload = new
            else:
                if inferencer is None:
                    det_config, det_weights, cat_ids = detector_spec(detector)
                    print(f"### Chargement du detecteur : {detector} "
                          f"({os.path.basename(det_config)})")
                    inferencer = DetInferencer(model=det_config, weights=det_weights,
                                               device=config.DEVICE or None,
                                               show_progress=False)
                print(f"### {header} -> DETECTION")
                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    raise IOError(f"Video illisible : {video_path}")
                cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                base = {"source_video": video_path, "detector": detector,
                        "screen_width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                        "screen_height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
                        "bbox_thr": config.BBOX_THR, "nms_thr": config.NMS_THR,
                        "use_clahe": config.USE_CLAHE}
                detections = []
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    _progress(len(detections), total, started)
                    image = _clahe(frame) if config.USE_CLAHE else frame
                    inst = inferencer(image, return_datasamples=True)["predictions"][0]
                    inst = inst.pred_instances.cpu().numpy()
                    keep = np.isin(inst.labels, cat_ids) & (inst.scores > config.BBOX_THR)
                    dets = [[round(float(v), 2) for v in b] + [round(float(s), 4)]
                            for b, s in zip(inst.bboxes[keep], inst.scores[keep])]
                    detections.append([dets[i] for i in _nms(dets, config.NMS_THR)])
                cap.release()
                sys.stdout.write("\r" + " " * 70 + "\r")
                base["n_frames"] = len(detections)
                payload = build_boxes_payload(base, detections, selection, boxes_cfg)

            os.makedirs(os.path.dirname(json_path), exist_ok=True)
            with open(json_path, "w") as f:
                json.dump(payload, f)
        except Exception as exc:
            print(f"\n###    ECHEC : {exc}")
            traceback.print_exc()
            results.append({"video": video_path, "status": "failed", "error": str(exc)})
            continue

        target = payload["target"]
        n = payload["n_frames"] or 1
        tracks_txt = (f"{target['n_tracks']} piste(s), " if "n_tracks" in target
                      else "plus centrale par frame, ")
        print(f"###    OK : {payload['n_frames']} frames, {tracks_txt}"
              f"sujet detecte {target['n_detected'] / n * 100:.1f}% + interpole "
              f"{target['n_interpolated'] / n * 100:.1f}%, sans boite "
              f"{target['n_missing'] / n * 100:.1f}% ({time.time() - started:.0f} s)")
        results.append({"video": video_path, "json": json_path, "status": "ok",
                        "stats": target})

    name = f"resume_pose.w{shard[0]}.json" if shard else "resume_pose.json"
    summary_path = write_summary(model, input_dir, output_dir, results, name,
                                 selection=dict(selection, boxes=boxes_cfg))
    print(f"\n### {prefix}{label} : {count_results(results)}. Bilan : {summary_path}")
    return results


class FixedBoxMMPose(object):
    """Modele MMPose sans detecteur : pose estimee dans la boite du sujet lue,
    frame par frame, dans le JSON de boites (meme interface que les backends)."""

    name = "mmpose"

    def __init__(self, pose_model_name):
        from backends.loading import describe_hardware
        from mmpose.apis import MMPoseInferencer

        describe_hardware()
        print(f"### Chargement du modele de pose : {pose_model_name} "
              f"(boites du sujet pre-calculees, sans detecteur)")
        kwargs = dict(pose2d=pose_model_name, det_model="whole_image")
        if config.DEVICE:
            kwargs["device"] = config.DEVICE
        self.model = MMPoseInferencer(**kwargs).inferencer.model
        self.boxes, self.frame_index = None, 0

    def begin_video(self, reference_json):
        with open(reference_json) as f:
            self.boxes = [s.get("bbox") for s in json.load(f)["snapshots"]]
        self.frame_index = 0

    def infer(self, frame, bbox_thr=None, nms_thr=None):
        import numpy as np
        from mmpose.apis import inference_topdown

        box = (self.boxes[self.frame_index] if self.frame_index < len(self.boxes)
               else None)
        self.frame_index += 1
        if not box:
            return []
        inst = inference_topdown(self.model, frame, np.array([box], dtype=float))[0]
        inst = inst.pred_instances
        return [{"bbox": [list(box)], "keypoints": np.asarray(inst.keypoints)[0].tolist(),
                 "keypoint_scores": np.asarray(inst.keypoint_scores)[0].tolist()}]


def boxes_changed(json_path, boxes_json):
    """True si le JSON de pose a ete fait avec d'autres boites que boxes_json
    (reglages de BOXES modifies depuis) : la video est alors retraitee."""
    if not os.path.exists(boxes_json):
        return False
    try:
        with open(json_path) as f:
            used = json.load(f).get("params", {}).get("boxes")
        with open(boxes_json) as f:
            current = json.load(f)["params"]
    except Exception:
        return True
    if not used:
        return True
    changed = {k: v for k, v in used.items() if k not in ("detector", "json")} != current
    if changed and _same_boxes(json_path, boxes_json):
        tag_boxes(json_path, boxes_json)   # memes boites : seuls les reglages notes changent
        return False
    if changed:
        print(f"### {os.path.basename(json_path)} : boites du sujet modifiees -> retraitement")
    return changed


def _same_boxes(json_path, boxes_json):
    """True si le JSON de pose a ete fait exactement avec les boites de boxes_json."""
    with open(json_path) as f:
        done = [s.get("bbox") for s in json.load(f).get("snapshots", [])]
    with open(boxes_json) as f:
        ref = [s.get("bbox") for s in json.load(f)["snapshots"]]
    if len(done) != len(ref):
        return False
    for a, b in zip(done, ref):
        if (a is None) != (b is None):
            return False
        if a is not None and max(abs(u - v) for u, v in zip(a, b)) > 0.05:
            return False
    return True


def tag_boxes(json_path, boxes_json):
    """Recopie dans le JSON de pose la source de chaque boite et le nombre de
    personnes detectees (la passe 2 ne voit que le sujet)."""
    if not os.path.exists(json_path):
        return
    with open(boxes_json) as f:
        boxes = json.load(f)
    with open(json_path) as f:
        payload = json.load(f)
    ref = boxes["snapshots"]
    for snap in payload.get("snapshots", []):
        i = snap["frame_index"]
        if i < len(ref):
            snap["bbox_source"] = ref[i]["bbox_source"]
            snap["n_persons_detected"] = ref[i]["n_persons_detected"]
    params = payload.setdefault("params", {})
    prefix = ("frame" if boxes["params"].get("strategy", "video") == "frame"
              else "video_track")
    params["person_selection"] = (f"{prefix}_closest_to_image_center"
                                  if boxes["params"]["mode"] == "center"
                                  else f"{prefix}_largest_bbox")
    params["person_tracking"] = None
    params["boxes"] = dict(boxes["params"], detector=boxes["detector"],
                           json=os.path.abspath(boxes_json))
    with open(json_path, "w") as f:
        json.dump(payload, f)


# ==========================================
# VIDEO ANNOTEE : TOUTES LES BOITES
# ==========================================
# ENABLE ne dessine les autres personnes que si le sujet est trouve, et en
# trait fin. L'adaptateur remplace a l'execution le dessin de pose2d.extractor :
# a chaque frame, TOUTES les boites detectees sont affichees (jaune, avec leur
# score), la boite du sujet en vert (comme ENABLE), et une ligne d'etat dit si
# le sujet est detecte, interpole ou non trouve. On voit ainsi si le choix de
# la boite est mauvais ou si la boite n'a pas pu etre trouvee.

COLOR_ALL_BOXES = (0, 220, 255)     # BGR jaune : toutes les personnes detectees
STATUS_COLORS = {"detected": (0, 200, 0), "interpolated": (0, 140, 255), None: (0, 0, 255)}
STATUS_TEXT = {"detected": "Sujet : detecte", "interpolated": "Sujet : boite interpolee",
               None: "Sujet : NON TROUVE"}

# Boites de la video en cours : JSON de la passe 1 (BOXES) ou predictions de
# la frame en cours (choix frame par frame)
_draw = {"detections": None, "sources": None, "current": []}


def set_annotation_boxes(boxes_json=None):
    """A appeler avant chaque video : boites de la passe 1, ou None."""
    _draw.update(detections=None, sources=None, current=[])
    if boxes_json and os.path.exists(boxes_json):
        with open(boxes_json) as f:
            payload = json.load(f)
        _draw["detections"] = payload.get("detections")
        _draw["sources"] = [s.get("bbox_source") for s in payload.get("snapshots", [])]


def _frame_item(items, frame_index, default=None):
    if items is None or frame_index is None or frame_index >= len(items):
        return default
    return items[frame_index]


def _score_of(prediction):
    score = prediction.get("bbox_score")
    try:
        return float(score[0] if hasattr(score, "__len__") else score)
    except (TypeError, ValueError, IndexError):
        return None


def install_annotation():
    """Remplace le dessin et note les boites de chaque frame (pose2d.extractor).

    A appeler apres install_person_selection (qui remet extractor.infer_frame).
    """
    import cv2
    import pose2d.extractor as extractor
    from pose2d import annotation, inference

    infer = extractor.infer_frame

    def infer_recording_boxes(frame, pose_model, *args, **kwargs):
        predictions = infer(frame, pose_model, *args, **kwargs)
        _draw["current"] = [list(inference._as_bbox(p)) + [_score_of(p)]
                            for p in predictions]
        return predictions

    def draw_all_boxes(frame, keypoints, bbox=None, other_bboxes=None, frame_index=None,
                       n_persons=None):
        if _draw["detections"] is not None:     # passe 1 : toutes les detections
            boxes = _frame_item(_draw["detections"], frame_index, [])
            source = _frame_item(_draw["sources"], frame_index)
        else:                                   # frame par frame
            boxes = _draw["current"]
            source = "detected"
        if bbox is None:
            source = None

        viz = annotation.draw_pose(frame, keypoints, bbox=bbox, other_bboxes=[],
                                   frame_index=frame_index, n_persons=len(boxes))
        for box in boxes:
            if bbox is not None and _iou(box, bbox) > 0.9:   # boite du sujet
                continue
            p1, p2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
            cv2.rectangle(viz, p1, p2, COLOR_ALL_BOXES, 2)
            if len(box) > 4 and box[4] is not None:
                cv2.putText(viz, f"{box[4]:.2f}", (p1[0] + 4, p1[1] + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_ALL_BOXES, 2, cv2.LINE_AA)
        if bbox is not None and source == "interpolated":
            cv2.putText(viz, "interpolee", (int(bbox[0]) + 4, int(bbox[3]) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, STATUS_COLORS["interpolated"], 2,
                        cv2.LINE_AA)
        cv2.putText(viz, STATUS_TEXT[source], (15, 40 + 3 * 32), color=STATUS_COLORS[source],
                    **annotation.TEXT_SETTINGS)
        return viz

    extractor.infer_frame = infer_recording_boxes
    extractor.draw_pose = draw_all_boxes


# ==========================================
# TRAITEMENT D'UN MODELE (dans le bon env)
# ==========================================

def model_identity(model):
    """(backend, nom du modele 2D, dossier de sortie) d'une entree de MODELS."""
    backend = model.get("backend", config.BACKEND)
    if backend == "boxes":   # passe 1 : boites du sujet
        return backend, model["detector"], model["label"]
    pose_model_name = model.get("pose_model") or config.default_pose_model(backend)
    return backend, pose_model_name, config.model_folder_name(pose_model_name,
                                                               label=model.get("label"))


def _log_prefix():
    return f"[W{config.WORKER_ID}] " if config.WORKER_ID is not None else ""


def process_model(model, input_dir, output_dir, annotate=True, overwrite=False,
                  recursive=False, shard=None, selection=None):
    """Toutes les videos du dossier avec un modele ; ecrit <sortie>/<label>/.

    shard=(i, n) : ce processus est le worker i parmi n et ne traite que les
    videos d'indices i, i+n, i+2n... ; son bilan va dans resume_pose.w<i>.json
    (fusionne ensuite par run_workers).
    """
    from pose2d.extractor import extract_video

    backend, pose_model_name, model_folder = model_identity(model)
    prefix = _log_prefix()
    selection = dict(DEFAULT_SELECTION, **(selection or {}))
    # Boites du sujet pre-calculees (passe 1) : une seule boite par frame, la
    # selection est deja faite
    box_label = model.get("boxes_label")
    if box_label:
        install_person_selection("largest", track=False)
    else:
        install_person_selection(**selection)
    install_annotation()

    videos = list_videos(input_dir, recursive)
    if shard:
        index, count = shard
        n_total = len(videos)
        videos = videos[index::count]
        print(f"### {prefix}{len(videos)} video(s) sur {n_total} pour ce worker.")
    else:
        print(f"### {len(videos)} video(s) dans {input_dir}")
    if not videos:
        return []

    # Boites lues dans le JSON de la passe 1, ou (Sapiens2 sans passe 1) dans
    # le JSON d'un autre modele, meme video
    ref_label = box_label or reference_label_of(model)

    pose_model = None   # charge seulement s'il reste une video a traiter
    results = []
    for idx, video_path in enumerate(videos, start=1):
        json_path, annotated_path = output_paths(video_path, input_dir, output_dir,
                                                 model_folder)
        header = f"{prefix}[{idx}/{len(videos)}] {os.path.relpath(video_path, input_dir)}"

        if (os.path.exists(json_path) and not overwrite
                and not (box_label and boxes_changed(json_path, output_paths(
                    video_path, input_dir, output_dir, box_label)[0]))):
            print(f"### {header} -> DEJA TRAITE")
            results.append({"video": video_path, "json": json_path, "status": "skipped"})
            continue

        reference_json = None
        if ref_label:
            reference_json = output_paths(video_path, input_dir, output_dir, ref_label)[0]
            if not os.path.exists(reference_json):
                msg = (f"pas de boites : JSON '{ref_label}' absent ({reference_json}). "
                       + ("La passe de boites a echoue ou n'a pas tourne (env "
                          "BOXES['env'] ?)." if box_label else
                          f"Placer le modele '{ref_label}' avant celui-ci dans MODELS."))
                print(f"### {header} -> IGNOREE, {msg}")
                results.append({"video": video_path, "status": "failed", "error": msg})
                continue

        if pose_model is None:
            if box_label and backend == "mmpose":
                pose_model = FixedBoxMMPose(pose_model_name)
            else:
                pose_model = load_model_entry(backend, pose_model_name,
                                              model.get("detector"), boxes_from=ref_label)

        print(f"### {header} -> TRAITEMENT")
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        out_video = annotated_path if annotate else None
        started = time.time()
        reset_person_tracking()
        set_annotation_boxes(reference_json if box_label else None)
        try:
            if hasattr(pose_model, "extract_video"):   # MediaPipe : extraction propre
                stats = pose_model.extract_video(video_path, json_path,
                                                 annotated_path=out_video, task=None)
            else:
                stats = extract_video(video_path=video_path, json_path=json_path,
                                      pose_model=pose_model, annotated_path=out_video,
                                      model_name=pose_model_name,
                                      reference_json=reference_json,
                                      max_joint_jump_ratio=None)   # pas de filtre anti-saut
                if box_label:
                    tag_boxes(json_path, reference_json)
                else:
                    tag_person_selection(json_path, **selection)
        except Exception as exc:
            print(f"\n###    ECHEC : {exc}")
            traceback.print_exc()
            results.append({"video": video_path, "status": "failed", "error": str(exc)})
            continue

        print(f"\n###    OK : {stats.get('n_frames')} frames, detection "
              f"{stats.get('detection_rate', 0) * 100:.1f}% "
              f"({time.time() - started:.0f} s)")
        results.append({"video": video_path, "json": json_path,
                        "annotated_video": out_video or "", "status": "ok",
                        "stats": stats})

    name = f"resume_pose.w{shard[0]}.json" if shard else "resume_pose.json"
    summary_path = write_summary(model, input_dir, output_dir, results, name,
                                 selection=selection)
    print(f"\n### {prefix}{model_folder} : {count_results(results)}. "
          f"Bilan : {summary_path}")
    return results


def count_results(results):
    n_ok = sum(r["status"] == "ok" for r in results)
    n_fail = sum(r["status"] == "failed" for r in results)
    return (f"{n_ok} traitee(s), {n_fail} echec(s), "
            f"{len(results) - n_ok - n_fail} deja faite(s)")


def write_summary(model, input_dir, output_dir, results, name="resume_pose.json",
                  selection=None):
    """Ecrit le bilan d'un modele dans <sortie>/<label>/<name>."""
    backend, pose_model_name, model_folder = model_identity(model)
    summary_dir = os.path.join(output_dir, model_folder)
    os.makedirs(summary_dir, exist_ok=True)
    summary_path = os.path.join(summary_dir, name)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"input_dir": input_dir, "backend": backend, "model": pose_model_name,
                   "label": model_folder,
                   "detector": model.get("detector") or DEFAULT_DETECTOR,
                   "person_selection": selection,
                   "videos": results},
                  f, indent=2, ensure_ascii=False, default=str)
    return summary_path


# ==========================================
# WORKERS PARALLELES
# ==========================================

def _relay_output(pipe, prefix):
    """Recopie la sortie d'un worker ligne par ligne, prefixee de son numero."""
    for raw in iter(pipe.readline, b""):
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if line:
            already = line.startswith(prefix) or line.startswith(f"### {prefix}")
            line = line if already else f"{prefix}{line}"
            try:
                print(line, flush=True)
            except UnicodeEncodeError:   # console non unicode (barres de progression)
                enc = sys.stdout.encoding or "ascii"
                print(line.encode(enc, errors="replace").decode(enc), flush=True)
    pipe.close()


def run_workers(n_workers, model, options):
    """Lance `n_workers` sous-processus du meme env, chacun sur une part des videos.

    Chaque worker charge son propre modele ; sa sortie est recopiee prefixee
    [Wi]. Les bilans partiels sont fusionnes dans resume_pose.json.
    """
    import threading

    print(f"### {n_workers} workers paralleles (python : {sys.executable})")
    procs = []
    for i in range(n_workers):
        job_file = write_job_file(model, dict(options, shard=[i, n_workers], n_workers=1),
                                  tag=f"w{i}")
        env = dict(os.environ, BATCH_POSE_WORKER=str(i), PYTHONUNBUFFERED="1",
                   PYTHONIOENCODING="utf-8")
        proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--job", job_file],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        thread = threading.Thread(target=_relay_output, args=(proc.stdout, f"[W{i}] "),
                                  daemon=True)
        thread.start()
        procs.append((i, proc, thread))

    ok = True
    for i, proc, thread in procs:
        proc.wait()
        thread.join()
        if proc.returncode != 0:
            print(f"### [ECHEC] worker {i} termine avec le code {proc.returncode}")
            ok = False

    merge_worker_summaries(model, options["output_dir"], options["input_dir"], n_workers,
                           selection=resolve_selection(model, options))
    return ok


def merge_worker_summaries(model, output_dir, input_dir, n_workers, selection=None):
    """Fusionne les resume_pose.w<i>.json des workers dans resume_pose.json."""
    summary_dir = os.path.join(output_dir, model_identity(model)[2])
    results = []
    for i in range(n_workers):
        part = os.path.join(summary_dir, f"resume_pose.w{i}.json")
        if not os.path.exists(part):
            print(f"### [ATTENTION] pas de bilan pour le worker {i}")
            continue
        with open(part, encoding="utf-8") as f:
            results.extend(json.load(f)["videos"])
        os.remove(part)
    results.sort(key=lambda r: r["video"])
    summary_path = write_summary(model, input_dir, output_dir, results, selection=selection)
    print(f"\n### {model_identity(model)[2]} : {count_results(results)}. "
          f"Bilan : {summary_path}")


# ==========================================
# ENVIRONNEMENTS CONDA
# ==========================================

# Module requis par backend, pour verifier que l'env courant convient
BACKEND_MODULES = {
    "boxes": "mmdet",
    "mmpose": "mmpose",
    "sapiens": "torch",
    "sapiens2": "transformers",
    "yolo_pose": "ultralytics",
    "openpose": "controlnet_aux",
    "mediapipe": "mediapipe",
}


def _importable(module_name):
    import importlib.util

    return importlib.util.find_spec(module_name) is not None


def current_env_name():
    return os.path.basename(sys.prefix.rstrip("\\/"))


def python_for_env(env_name):
    """Interpreteur python d'un env conda, ou None s'il est introuvable."""
    exe = "python.exe" if os.name == "nt" else os.path.join("bin", "python")
    candidates = [os.path.dirname(sys.prefix)]
    if os.environ.get("CONDA_PREFIX"):
        candidates.append(os.path.dirname(os.environ["CONDA_PREFIX"]))
    candidates.append(os.path.join(os.path.expanduser("~"), ".conda", "envs"))
    try:
        base = subprocess.run(["conda", "info", "--base"], capture_output=True, text=True,
                              timeout=20, shell=(os.name == "nt")).stdout.strip()
        if base:
            candidates.append(os.path.join(base, "envs"))
    except Exception:
        pass
    for envs_dir in candidates:
        path = os.path.join(envs_dir, env_name, exe)
        if os.path.exists(path):
            return path
    return None


def write_job_file(model, options, tag=""):
    """Ecrit la description d'un travail (modele, options) en JSON temporaire."""
    job_dir = os.path.join(tempfile.gettempdir(), "bambi_pose_jobs")
    os.makedirs(job_dir, exist_ok=True)
    job_file = os.path.join(job_dir,
                            f"job_{os.getpid()}_{model.get('label', 'x')}{tag}.json")
    with open(job_file, "w", encoding="utf-8") as f:
        json.dump({"model": {k: v for k, v in model.items() if k != "env"},
                   "options": options}, f)
    return job_file


def run_in_env(env_name, model, options):
    """Execute un modele dans un sous-processus lance avec le python de `env_name`."""
    python = python_for_env(env_name)
    if not python:
        print(f"### [IGNORE] env conda '{env_name}' introuvable sur cette machine.")
        return False

    job_file = write_job_file(model, options)
    print(f"### -> bascule vers l'env '{env_name}' : {python}")
    result = subprocess.run([python, os.path.abspath(__file__), "--job", job_file])
    if result.returncode != 0:
        print(f"### [ECHEC] sous-processus '{env_name}' termine avec le code "
              f"{result.returncode}")
    return result.returncode == 0


def run_model_here(model, options):
    """Execute un modele dans l'env courant : en sequentiel, en workers
    (n_workers > 1), ou la part d'un worker (options["shard"])."""
    backend = model.get("backend", config.BACKEND)
    module = BACKEND_MODULES.get(backend)
    if module and not _importable(module):
        print(f"### [IGNORE] '{module}' absent de l'env '{current_env_name()}' : "
              f"renseigner \"env\" pour ce modele.")
        return
    if backend == "openpose_cmu" and not os.path.isfile(config.OPENPOSE_CMU_EXE):
        print(f"### [IGNORE] OpenPoseDemo introuvable ({config.OPENPOSE_CMU_EXE}).")
        return

    shard = options.get("shard")
    n_workers = int(model.get("n_workers", options.get("n_workers", 1)))
    if not shard and n_workers > 1:
        run_workers(n_workers, model, options)
        return

    if backend == "boxes":
        process_boxes(model, input_dir=options["input_dir"], output_dir=options["output_dir"],
                      overwrite=options["overwrite"], recursive=options["recursive"],
                      shard=tuple(shard) if shard else None,
                      selection=resolve_selection(model, options),
                      boxes_cfg=options.get("boxes"))
        return
    process_model(model, input_dir=options["input_dir"], output_dir=options["output_dir"],
                  annotate=options["annotate"], overwrite=options["overwrite"],
                  recursive=options["recursive"], shard=tuple(shard) if shard else None,
                  selection=resolve_selection(model, options))


def resolve_selection(model, options):
    """Reglages de selection d'un modele : defaut < PERSON_SELECTION < entree MODELS."""
    return dict(DEFAULT_SELECTION, **(options.get("selection") or {}),
                **(model.get("selection") or {}))


def run_models(models, input_dir, output_dir, annotate=True, overwrite=False,
               recursive=False, n_workers=1, selection=None, detector=None, boxes=None):
    """Enchaine les modeles de MODELS, chacun dans son env.

    n_workers > 1 : les videos d'un modele sont reparties entre autant de
    sous-processus (surchargeable par entree de MODELS avec "n_workers").
    boxes : reglages de la passe de boites (voir DEFAULT_BOXES) ; si "enabled",
    les modeles mmpose / sapiens2 n'estiment la pose que dans la boite du sujet
    choisie par boxes["strategy"] ("frame" : plus centrale a chaque frame ;
    "video" : piste choisie sur toute la video).
    """
    input_dir = os.path.abspath(input_dir)
    output_dir = os.path.abspath(output_dir)
    if not os.path.isdir(input_dir):
        raise SystemExit(f"### [ARRET] dossier d'entree introuvable : {input_dir}")
    options = dict(input_dir=input_dir, output_dir=output_dir, annotate=annotate,
                   overwrite=overwrite, recursive=recursive, n_workers=n_workers,
                   selection=selection or {})
    for sel in [selection or {}] + [m.get("selection") or {} for m in models]:
        unknown = set(sel) - set(DEFAULT_SELECTION)
        if unknown:
            raise SystemExit(f"### [ARRET] cle(s) de PERSON_SELECTION inconnue(s) : "
                             f"{sorted(unknown)} (attendu {sorted(DEFAULT_SELECTION)})")
        if sel.get("mode", "largest") not in PERSON_SELECTIONS:
            raise SystemExit(f"### [ARRET] mode de selection inconnu : {sel['mode']!r} "
                             f"(attendu {PERSON_SELECTIONS})")

    for model in models:
        name = model.get("detector", detector)
        if name is not None and name not in DETECTORS:
            raise SystemExit(f"### [ARRET] detecteur inconnu : {name!r} "
                             f"(attendu {sorted(DETECTORS)})")

    boxes = dict(DEFAULT_BOXES, **(boxes or {}))
    unknown = set(boxes) - set(DEFAULT_BOXES)
    if unknown:
        raise SystemExit(f"### [ARRET] cle(s) de BOXES inconnue(s) : {sorted(unknown)} "
                         f"(attendu {sorted(DEFAULT_BOXES)})")
    if boxes["strategy"] not in BOX_STRATEGIES:
        raise SystemExit(f"### [ARRET] BOXES['strategy'] inconnu : {boxes['strategy']!r} "
                         f"(attendu {BOX_STRATEGIES})")
    options["boxes"] = boxes

    # Detecteur porte par chaque entree (transmis aux sous-processus et workers)
    models = [dict(m, detector=m.get("detector", detector) or DEFAULT_DETECTOR)
              for m in models]
    if boxes["enabled"]:
        # Passe 1 (une par detecteur utilise), placee avant les modeles de pose
        passes = []
        for m in models:
            if m.get("backend", config.BACKEND) not in BOX_BACKENDS:
                continue
            m["boxes_label"] = boxes_label(m["detector"])
            if all(p["label"] != m["boxes_label"] for p in passes):
                passes.append({"backend": "boxes", "detector": m["detector"],
                               "label": m["boxes_label"], "env": boxes["env"]})
        models = passes + models

    last_mmpose_label = None
    for index, model in enumerate(models, start=1):
        backend = model.get("backend", config.BACKEND)
        # Sapiens2 sans "boxes_from" : boites du dernier modele mmpose de la liste
        if (backend == "sapiens2" and not model.get("boxes_from") and last_mmpose_label
                and not model.get("boxes_label")):
            model["boxes_from"] = last_mmpose_label
        if backend == "mmpose":
            last_mmpose_label = model_identity(model)[2]
        env = model.get("env")
        label = model.get("label") or model.get("pose_model") or backend
        if backend == "boxes":
            boxes_txt = (f"detection + choix du sujet "
                         f"{'a chaque frame' if boxes['strategy'] == 'frame' else 'sur toute la video'}"
                         f", {model['detector']}")
        elif model.get("boxes_label"):
            boxes_txt = f"boites du sujet '{model['boxes_label']}'"
        elif backend == "sapiens2":
            boxes_txt = f"boites du JSON '{reference_label_of(model)}'"
        else:
            boxes_txt = f"detecteur {model['detector']}"
            if boxes["enabled"]:
                boxes_txt += " (backend sans boites imposees : choix frame par frame)"
        print(f"\n{'=' * 70}")
        print(f"### MODELE {index}/{len(models)} : {label} "
              f"(backend {backend}, env {env or current_env_name()}, {boxes_txt}, "
              f"{model.get('n_workers', n_workers)} worker(s))")
        print(f"{'=' * 70}")

        if env and env != current_env_name():
            run_in_env(env, model, options)
        else:
            run_model_here(model, options)


# ==========================================
# ENTREE
# ==========================================

if __name__ == "__main__":
    # Mode sous-processus (voir run_in_env) : un seul modele decrit dans un JSON.
    if len(sys.argv) >= 3 and sys.argv[1] == "--job":
        with open(sys.argv[2], encoding="utf-8") as f:
            job = json.load(f)
        run_model_here(job["model"], job["options"])
        sys.exit(0)

    # Dossiers (surchargeables en ligne de commande : script.py <entree> <sortie>)
    INPUT_DIR = r"S:\KLab\#SHARE\RESEARCH\BAMBI\Data\Kinematic analysis\Testdata for markerless"
    OUTPUT_DIR = r"S:\KLab\#SHARE\RESEARCH\BAMBI\Data\Kinematic analysis\result_data_markerless"
    if len(sys.argv) >= 3:
        INPUT_DIR, OUTPUT_DIR = sys.argv[1], sys.argv[2]

    ANNOTATE = True       # ecrire la video annotee
    OVERWRITE = True     # retraiter les videos deja faites
    RECURSIVE = False     # inclure les sous-dossiers de INPUT_DIR

    # Processus paralleles par modele (1 = sequentiel), surchargeable par entree
    # de MODELS avec "n_workers". Chaque worker charge son propre modele et traite
    # une part des videos. En CPU, 2 workers suffisent en general ; avec un GPU,
    # ~3 Go de VRAM par worker RTMW-x, le gain plafonne vers 3-4 workers.
    N_WORKERS = 1

    # Detecteur de personnes des modeles mmpose (surchargeable par entree de
    # MODELS avec "detector"). mAP COCO = moyenne sur 80 classes, PAS le score
    # sur les personnes (encore moins sur les bebes) : choisir avec
    # comparer_detecteurs.py sur ses videos.
    #   "rtmdet-m-person"  -> defaut ENABLE, specialise personne (COCO+Objects365), rapide
    #   "rtmdet-x"         -> mAP 52.6, 377 Mo, generaliste 80 classes
    #   "dino-r50"         -> mAP 50.1, 253 Mo, generaliste, transformer
    #   "dino-swin-l"      -> mAP 57.2, 837 Mo, generaliste, le plus lent
    #   "yolox-x-humanart" -> specialise humain (Human-Art : photos + dessins,
    #                         sculptures, poses inhabituelles), AP 61.3 sur Human-Art
    DETECTOR = "rtmdet-m-person"   # meilleur sur 9 videos BAMBI (comparer_detecteurs, 2026-12-07)


    # Personne analysee quand plusieurs sont detectees (surchargeable par entree
    # de MODELS avec "selection": {...}, memes cles) :
    PERSON_SELECTION = {
        # Choix initial : "largest" = plus grande boite (comportement ENABLE),
        # "center" = boite dont le centre est le plus proche du centre de l'image
        "mode": "center",
        # Avec "center" : ignore les boites plus petites que cette fraction de la
        # plus grande (ex. 0.2 pour ecarter une personne lointaine au centre) ;
        # 0 = aucune exclusion (si le sujet peut etre plus petit qu'un adulte)
        "min_area_ratio": 0.0,
        # Suivi : une fois la personne choisie, garder a chaque frame la boite qui
        # recouvre le plus celle de la frame precedente (pas de bascule)
        "track": True,
        # Recouvrement (IoU) minimal avec la boite precedente ; en dessous, la
        # frame est "pas de detection" plutot qu'une autre personne
        "track_min_iou": 0.3,
        # Frames perdues d'affilee avant de re-choisir par le critere initial
        # (None = jamais)
        "reacquire_after": 60,
    }

    # Boites du sujet calculees AVANT la pose (modeles mmpose et sapiens2) :
    # passe 1 = DETECTOR sur toutes les frames, choix de la boite du sujet ;
    # passe 2 = pose dans cette seule boite. Les autres backends gardent le
    # choix frame par frame.
    BOXES = {
        "enabled": True,
        # Env conda de la passe 1 (il faut mmdet)
        "env": "MMPose_PhD",
        # "frame" : a chaque frame, la boite la plus centrale (PERSON_SELECTION
        #           ["mode"] = "center") ; interpolation UNIQUEMENT sur les
        #           frames ou aucune boite n'est detectee.
        # "video" : piste du sujet choisie sur toute la video (reglages link_*,
        #           min_coverage, stitch_candidates ci-dessous, ignores en "frame")
        "strategy": "frame",
        # Trou (frames sans detection) comble par interpolation de la boite si
        # <= n frames (0 = aucun, None = sans limite) ; rien n'est invente avant
        # la premiere ni apres la derniere boite
        "fill_gaps": 200,
        # [mode "video"] Deux boites sont la meme personne si IoU >= link_iou et aires dans un
        # rapport <= max_area_change ; une piste survit a link_max_gap frames vides
        "link_iou": 0.3,
        "link_max_gap": 200,
        "max_area_change": 2.0,
        # Piste candidate au titre de sujet si presente sur >= cette fraction
        # des frames ou quelqu'un est detecte (ecarte les passages brefs)
        "min_coverage": 0.1,
        # Ajouter aussi les autres pistes candidates (de la plus centrale a la
        # moins centrale) la ou elles ne chevauchent pas le sujet : utile si la
        # boite du sujet change brusquement (bebe deplace, camera recadree)
        "stitch_candidates": True,
    }

    # Modeles 2D, lances dans l'ordre (decommenter ceux a utiliser).
    # "label" nomme le sous-dossier de sortie ; "env" est l'env conda du modele
    # (sous-processus si different de l'env courant). Seuils et points ecrits :
    # config.py du pipeline ENABLE.
    MODELS = [
        {   # RTMW + DINO : produit les boîtes (bébé choisi au centre + suivi)
            "backend": "mmpose",
            "pose_model": config.POSE_MODEL,
            "label": config.POSE_MODEL_LABEL,
            "env": "MMPose_PhD",
        },
        # {   # top-down convolutif, corps entier : 23 points + mains (defaut)
        #     "backend": "mmpose",
        #     "pose_model": config.POSE_MODEL,
        #     "label": config.POSE_MODEL_LABEL,
        #     "env": "MMPose_PhD",
        # },
        # {   # plus leger
        #     "backend": "mmpose",
        #     "pose_model": "rtmw-l_8xb320-270e_cocktail14-384x288",
        #     "label": "rtmw-l-wholebody",
        #     "env": "MMPose_PhD",
        # },
        # {   # plus rapide
        #     "backend": "mmpose",
        #     "pose_model": "rtmpose-l_8xb32-270e_coco-wholebody-384x288",
        #     "label": "rtmpose-l-wholebody",
        #     "env": "MMPose_PhD",
        # },
        # {   # top-down transformer, 17 points COCO (pas de pieds)
        #     "backend": "mmpose",
        #     "pose_model": config.VITPOSE_H_MODEL,
        #     "label": "vitpose-h",
        #     "env": "MMPose_PhD",
        # },
        # {   # one-stage, 17 points COCO
        #     "backend": "yolo_pose",
        #     "pose_model": config.YOLO_POSE_WEIGHTS,
        #     "label": "yolo11x-pose",
        #     "env": "MMPose_PhD",
        # },
        # {   # MediaPipe BlazePose, 33 points (format JSON MediaPipe)
        #     "backend": "mediapipe",
        #     "pose_model": "full",          # "lite" / "full" / "heavy"
        #     "label": "mediapipe-full",
        #     "env": "mediapipe_env",
        # },
        # {   # OpenPose d'origine (CMU), BODY_25 : COCO-17 + pieds
        #     "backend": "openpose_cmu",
        #     "pose_model": config.OPENPOSE_CMU_EXE,
        #     "label": "openpose-body25",
        #     "env": "MMPose_PhD",
        # },
        # {   # OpenPose portage PyTorch, bottom-up, COCO-17
        #     "backend": "openpose",
        #     "pose_model": config.OPENPOSE_REPO,
        #     "label": "openpose-body",
        #     "env": "openpose_env",
        # },
        # {   # Sapiens (TorchScript), Goliath-308 -> 23 points + mains
        #     "backend": "sapiens",
        #     "pose_model": config.SAPIENS_CHECKPOINT,
        #     "label": "sapiens-0.6b",
        #     "env": "MMPose_PhD",
        # },


        {   # Sapiens2 : lit les boites du JSON RTMW (lancer RTMW avant)
            "backend": "sapiens2",
            "pose_model": config.SAPIENS2_0_4b_MODEL,
            "label": "sapiens2-0.4b",
            "env": "Sapiens2",
        },
    ]

    print("### DEMARRAGE")
    run_models(MODELS, INPUT_DIR, OUTPUT_DIR, annotate=ANNOTATE, overwrite=OVERWRITE,
               recursive=RECURSIVE, n_workers=N_WORKERS,
               selection=PERSON_SELECTION, detector=DETECTOR, boxes=BOXES)
    print("\n### TERMINE")
