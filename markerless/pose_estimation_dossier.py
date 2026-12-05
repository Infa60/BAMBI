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
    r"C:\Users\bourgema\OneDrive - Université de Genève\Documents\ENABLE\WP3\wp3"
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
#   nom -> (config relative a mmdet/.mim/configs, poids, classes gardees, AP COCO)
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
        dist = [np.hypot((boxes[i][0] + boxes[i][2]) / 2 - width / 2,
                         (boxes[i][1] + boxes[i][3]) / 2 - height / 2) for i in candidates]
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
# TRAITEMENT D'UN MODELE (dans le bon env)
# ==========================================

def model_identity(model):
    """(backend, nom du modele 2D, dossier de sortie) d'une entree de MODELS."""
    backend = model.get("backend", config.BACKEND)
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
    install_person_selection(**selection)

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

    # Sapiens2 : boites lues dans le JSON d'un autre modele, meme video
    ref_label = reference_label_of(model)

    pose_model = None   # charge seulement s'il reste une video a traiter
    results = []
    for idx, video_path in enumerate(videos, start=1):
        json_path, annotated_path = output_paths(video_path, input_dir, output_dir,
                                                 model_folder)
        header = f"{prefix}[{idx}/{len(videos)}] {os.path.relpath(video_path, input_dir)}"

        if os.path.exists(json_path) and not overwrite:
            print(f"### {header} -> DEJA TRAITE")
            results.append({"video": video_path, "json": json_path, "status": "skipped"})
            continue

        reference_json = None
        if ref_label:
            reference_json = output_paths(video_path, input_dir, output_dir, ref_label)[0]
            if not os.path.exists(reference_json):
                msg = (f"pas de boites : JSON '{ref_label}' absent ({reference_json}). "
                       f"Placer le modele '{ref_label}' avant celui-ci dans MODELS.")
                print(f"### {header} -> IGNOREE, {msg}")
                results.append({"video": video_path, "status": "failed", "error": msg})
                continue

        if pose_model is None:
            pose_model = load_model_entry(backend, pose_model_name, model.get("detector"),
                                          boxes_from=ref_label)

        print(f"### {header} -> TRAITEMENT")
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        out_video = annotated_path if annotate else None
        started = time.time()
        reset_person_tracking()
        try:
            if hasattr(pose_model, "extract_video"):   # MediaPipe : extraction propre
                stats = pose_model.extract_video(video_path, json_path,
                                                 annotated_path=out_video, task=None)
            else:
                stats = extract_video(video_path=video_path, json_path=json_path,
                                      pose_model=pose_model, annotated_path=out_video,
                                      model_name=pose_model_name,
                                      reference_json=reference_json)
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
            print(line if already else f"{prefix}{line}", flush=True)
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

    process_model(model, input_dir=options["input_dir"], output_dir=options["output_dir"],
                  annotate=options["annotate"], overwrite=options["overwrite"],
                  recursive=options["recursive"], shard=tuple(shard) if shard else None,
                  selection=resolve_selection(model, options))


def resolve_selection(model, options):
    """Reglages de selection d'un modele : defaut < PERSON_SELECTION < entree MODELS."""
    return dict(DEFAULT_SELECTION, **(options.get("selection") or {}),
                **(model.get("selection") or {}))


def run_models(models, input_dir, output_dir, annotate=True, overwrite=False,
               recursive=False, n_workers=1, selection=None, detector=None):
    """Enchaine les modeles de MODELS, chacun dans son env.

    n_workers > 1 : les videos d'un modele sont reparties entre autant de
    sous-processus (surchargeable par entree de MODELS avec "n_workers").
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

    last_mmpose_label = None
    for index, model in enumerate(models, start=1):
        # Detecteur porte par l'entree (transmis aux sous-processus et workers)
        model = dict(model, detector=model.get("detector", detector) or DEFAULT_DETECTOR)
        backend = model.get("backend", config.BACKEND)
        # Sapiens2 sans "boxes_from" : boites du dernier modele mmpose de la liste
        if backend == "sapiens2" and not model.get("boxes_from") and last_mmpose_label:
            model["boxes_from"] = last_mmpose_label
        if backend == "mmpose":
            last_mmpose_label = model_identity(model)[2]
        env = model.get("env")
        label = model.get("label") or model.get("pose_model") or backend
        boxes = (f"boites du JSON '{reference_label_of(model)}'" if backend == "sapiens2"
                 else f"detecteur {model['detector']}")
        print(f"\n{'=' * 70}")
        print(f"### MODELE {index}/{len(models)} : {label} "
              f"(backend {backend}, env {env or current_env_name()}, {boxes}, "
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
    INPUT_DIR = r"C:\chemin\vers\videos"
    OUTPUT_DIR = r"C:\chemin\vers\sortie"
    if len(sys.argv) >= 3:
        INPUT_DIR, OUTPUT_DIR = sys.argv[1], sys.argv[2]

    ANNOTATE = True       # ecrire la video annotee
    OVERWRITE = False     # retraiter les videos deja faites
    RECURSIVE = False     # inclure les sous-dossiers de INPUT_DIR

    # Processus paralleles par modele (1 = sequentiel), surchargeable par entree
    # de MODELS avec "n_workers". Chaque worker charge son propre modele et traite
    # une part des videos. En CPU, 2 workers suffisent en general ; avec un GPU,
    # ~3 Go de VRAM par worker RTMW-x, le gain plafonne vers 3-4 workers.
    N_WORKERS = 1

    # Detecteur de personnes des modeles mmpose (surchargeable par entree de
    # MODELS avec "detector"). AP COCO / poids / vitesse :
    #   "rtmdet-m-person" -> defaut ENABLE, rapide
    #   "rtmdet-x"        -> AP 52.6, 377 Mo, ~2-3x plus lent que rtmdet-m
    #   "dino-r50"        -> AP 50.1, 253 Mo, transformer : plus robuste aux occlusions
    #   "dino-swin-l"     -> AP 57.2, 837 Mo, le meilleur, tres lent sans GPU
    DETECTOR = "rtmdet-x"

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

    # Modeles 2D, lances dans l'ordre (decommenter ceux a utiliser).
    # "label" nomme le sous-dossier de sortie ; "env" est l'env conda du modele
    # (sous-processus si different de l'env courant). Seuils et points ecrits :
    # config.py du pipeline ENABLE.
    MODELS = [
        {   # top-down convolutif, corps entier : 23 points + mains (defaut)
            "backend": "mmpose",
            "pose_model": config.POSE_MODEL,
            "label": config.POSE_MODEL_LABEL,
            "env": "MMPose_PhD",
        },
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
        # {   # Sapiens2 : pas de detecteur propre, il relit les boites (personne
        #     # deja choisie) du JSON d'un modele mmpose place AVANT lui dans la
        #     # liste ; "boxes_from" = label de ce modele (defaut : le dernier
        #     # modele mmpose de la liste)
        #     "backend": "sapiens2",
        #     "pose_model": config.SAPIENS2_0_4b_MODEL,
        #     "label": "sapiens2-0.4b",
        #     "env": "Sapiens2",
        #     # "boxes_from": "rtmw-x-wholebody",
        # },
    ]

    print("### DEMARRAGE")
    run_models(MODELS, INPUT_DIR, OUTPUT_DIR, annotate=ANNOTATE, overwrite=OVERWRITE,
               recursive=RECURSIVE, n_workers=N_WORKERS,
               selection=PERSON_SELECTION, detector=DETECTOR)
    print("\n### TERMINE")
