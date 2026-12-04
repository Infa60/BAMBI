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
# TRAITEMENT D'UN MODELE (dans le bon env)
# ==========================================

def process_model(model, input_dir, output_dir, annotate=True, overwrite=False,
                  recursive=False):
    """Toutes les videos du dossier avec un modele ; ecrit <sortie>/<label>/."""
    from backends.loading import load_pose_model
    from pose2d.extractor import extract_video

    backend = model.get("backend", config.BACKEND)
    pose_model_name = model.get("pose_model") or config.default_pose_model(backend)
    model_folder = config.model_folder_name(pose_model_name, label=model.get("label"))

    videos = list_videos(input_dir, recursive)
    print(f"### {len(videos)} video(s) dans {input_dir}")
    if not videos:
        return []

    pose_model = None   # charge seulement s'il reste une video a traiter
    results = []
    for idx, video_path in enumerate(videos, start=1):
        json_path, annotated_path = output_paths(video_path, input_dir, output_dir,
                                                 model_folder)
        header = f"[{idx}/{len(videos)}] {os.path.relpath(video_path, input_dir)}"

        if os.path.exists(json_path) and not overwrite:
            print(f"### {header} -> DEJA TRAITE")
            results.append({"video": video_path, "json": json_path, "status": "skipped"})
            continue

        if pose_model is None:
            pose_model = load_pose_model(pose_model_name, backend=backend)

        # Backends qui reutilisent les boites d'un autre modele (Sapiens2 avec
        # SAPIENS2_DETECTOR = "json:<label>") : JSON de ce label, meme video.
        reference_json = None
        reference_label = getattr(pose_model, "reference_label", None)
        if reference_label:
            reference_json = output_paths(video_path, input_dir, output_dir,
                                          reference_label)[0]

        print(f"### {header} -> TRAITEMENT")
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        out_video = annotated_path if annotate else None
        started = time.time()
        try:
            if hasattr(pose_model, "extract_video"):   # MediaPipe : extraction propre
                stats = pose_model.extract_video(video_path, json_path,
                                                 annotated_path=out_video, task=None)
            else:
                stats = extract_video(video_path=video_path, json_path=json_path,
                                      pose_model=pose_model, annotated_path=out_video,
                                      model_name=pose_model_name,
                                      reference_json=reference_json)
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

    summary_dir = os.path.join(output_dir, model_folder)
    os.makedirs(summary_dir, exist_ok=True)
    summary_path = os.path.join(summary_dir, "resume_pose.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"input_dir": input_dir, "backend": backend, "model": pose_model_name,
                   "label": model_folder, "videos": results},
                  f, indent=2, ensure_ascii=False, default=str)

    n_ok = sum(r["status"] == "ok" for r in results)
    n_fail = sum(r["status"] == "failed" for r in results)
    print(f"\n### {model_folder} : {n_ok} traitee(s), {n_fail} echec(s), "
          f"{len(results) - n_ok - n_fail} deja faite(s). Bilan : {summary_path}")
    return results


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


def run_in_env(env_name, model, job_options):
    """Execute un modele dans un sous-processus lance avec le python de `env_name`."""
    python = python_for_env(env_name)
    if not python:
        print(f"### [IGNORE] env conda '{env_name}' introuvable sur cette machine.")
        return False

    job_dir = os.path.join(tempfile.gettempdir(), "bambi_pose_jobs")
    os.makedirs(job_dir, exist_ok=True)
    job_file = os.path.join(job_dir, f"job_{os.getpid()}_{model.get('label', 'x')}.json")
    with open(job_file, "w", encoding="utf-8") as f:
        json.dump({"model": {k: v for k, v in model.items() if k != "env"},
                   "options": job_options}, f)

    print(f"### -> bascule vers l'env '{env_name}' : {python}")
    result = subprocess.run([python, os.path.abspath(__file__), "--job", job_file])
    if result.returncode != 0:
        print(f"### [ECHEC] sous-processus '{env_name}' termine avec le code "
              f"{result.returncode}")
    return result.returncode == 0


def run_models(models, input_dir, output_dir, annotate=True, overwrite=False,
               recursive=False):
    """Enchaine les modeles de MODELS, chacun dans son env."""
    input_dir = os.path.abspath(input_dir)
    output_dir = os.path.abspath(output_dir)
    if not os.path.isdir(input_dir):
        raise SystemExit(f"### [ARRET] dossier d'entree introuvable : {input_dir}")
    options = dict(input_dir=input_dir, output_dir=output_dir, annotate=annotate,
                   overwrite=overwrite, recursive=recursive)

    for index, model in enumerate(models, start=1):
        backend = model.get("backend", config.BACKEND)
        env = model.get("env")
        label = model.get("label") or model.get("pose_model") or backend
        print(f"\n{'=' * 70}")
        print(f"### MODELE {index}/{len(models)} : {label} "
              f"(backend {backend}, env {env or current_env_name()})")
        print(f"{'=' * 70}")

        if env and env != current_env_name():
            run_in_env(env, model, options)
            continue

        module = BACKEND_MODULES.get(backend)
        if module and not _importable(module):
            print(f"### [IGNORE] '{module}' absent de l'env '{current_env_name()}' : "
                  f"renseigner \"env\" pour ce modele.")
            continue
        if backend == "openpose_cmu" and not os.path.isfile(config.OPENPOSE_CMU_EXE):
            print(f"### [IGNORE] OpenPoseDemo introuvable ({config.OPENPOSE_CMU_EXE}).")
            continue

        process_model(model, **options)


# ==========================================
# ENTREE
# ==========================================

if __name__ == "__main__":
    # Mode sous-processus (voir run_in_env) : un seul modele decrit dans un JSON.
    if len(sys.argv) >= 3 and sys.argv[1] == "--job":
        with open(sys.argv[2], encoding="utf-8") as f:
            job = json.load(f)
        process_model(job["model"], **job["options"])
        sys.exit(0)

    # Dossiers (surchargeables en ligne de commande : script.py <entree> <sortie>)
    INPUT_DIR = r"C:\chemin\vers\videos"
    OUTPUT_DIR = r"C:\chemin\vers\sortie"
    if len(sys.argv) >= 3:
        INPUT_DIR, OUTPUT_DIR = sys.argv[1], sys.argv[2]

    ANNOTATE = True       # ecrire la video annotee
    OVERWRITE = False     # retraiter les videos deja faites
    RECURSIVE = False     # inclure les sous-dossiers de INPUT_DIR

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
        # {   # Sapiens2 : lit les boites du JSON RTMW (lancer RTMW avant)
        #     "backend": "sapiens2",
        #     "pose_model": config.SAPIENS2_0_4b_MODEL,
        #     "label": "sapiens2-0.4b",
        #     "env": "Sapiens2",
        # },
    ]

    print("### DEMARRAGE")
    run_models(MODELS, INPUT_DIR, OUTPUT_DIR, annotate=ANNOTATE, overwrite=OVERWRITE,
               recursive=RECURSIVE)
    print("\n### TERMINE")
