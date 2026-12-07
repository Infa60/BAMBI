"""Compare les detecteurs de personnes sur ses propres videos (env MMPose_PhD).

Fait pour tourner en batch (la nuit) : chaque detecteur de DETECTORS
(pose_estimation_dossier.py) passe sur toutes les frames de toutes les videos,
puis un bilan compare les detecteurs et designe le meilleur.

Mesures, par video et au total :
  - % de frames ou au moins une personne est trouvee, selon le seuil de
    confiance (le pipeline garde les boites >= BBOX_THR de config.py) ;
  - score median de la meilleure personne ;
  - frames "sauvees" : personne trouvee par ce detecteur mais pas par le
    detecteur par defaut (rtmdet-m-person) ;
  - temps par frame ;
  - quand il n'y a pas de personne : la classe COCO vue a la place
    (ex. "teddy bear", "bed" = le bebe est vu mais pas comme une personne).

Ecrit (et met a jour apres chaque detecteur, en cas d'arret en cours de nuit) :
  <sortie>/comparaison_detecteurs.txt   le bilan affiche
  <sortie>/comparaison_detecteurs.json  les chiffres par video et par detecteur

    python comparer_detecteurs.py <video_ou_dossier>
    python comparer_detecteurs.py <dossier> --sortie D:\\bilan --detecteurs rtmdet-m-person dino-swin-l
    python comparer_detecteurs.py <dossier> --frames 300      (300 frames par video, plus rapide)

Rien d'autre n'est ecrit ; les poids absents sont telecharges (cache torch).
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime

import cv2
import numpy as np

import pose_estimation_dossier as P

config = P.config
THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.5)
REFERENCE = P.DEFAULT_DETECTOR

# Dossier des sorties (bilan .txt et .json), surchargeable avec --sortie
OUTPUT_DIR = r"S:\KLab\#SHARE\RESEARCH\BAMBI\Data\Kinematic analysis\Test_detecteur"


def iter_frames(video_path, n_frames=None):
    """Toutes les frames (n_frames None) ou n_frames reparties dans la video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        if not n_frames or n_frames >= total:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                yield frame
        else:
            for index in np.linspace(0, total - 1, n_frames).astype(int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ret, frame = cap.read()
                if ret:
                    yield frame
    finally:
        cap.release()


def run_detector(detector, videos, input_dir, n_frames):
    """Meilleur score de personne par frame, pour chaque video."""
    from mmdet.apis import DetInferencer
    from pose2d.extractor import _clahe

    det_config, det_weights, cat_ids = P.detector_spec(detector)
    inferencer = DetInferencer(model=det_config, weights=det_weights,
                               device=config.DEVICE or None, show_progress=False)
    classes = inferencer.model.dataset_meta.get("classes", ())
    out = {}
    for i, video in enumerate(videos, start=1):
        name = os.path.relpath(video, input_dir)
        best, others = [], Counter()
        started = time.time()
        for frame in iter_frames(video, n_frames):
            image = _clahe(frame) if config.USE_CLAHE else frame
            inst = inferencer(image, return_datasamples=True)["predictions"][0]
            inst = inst.pred_instances.cpu().numpy()
            person = np.isin(inst.labels, cat_ids)
            best.append(round(float(inst.scores[person].max()), 4) if person.any() else 0.0)
            if best[-1] < config.BBOX_THR and (~person).any() and len(classes) > 1:
                top = int(np.argmax(np.where(person, -1, inst.scores)))
                if inst.scores[top] >= 0.1:
                    others[classes[inst.labels[top]]] += 1
        elapsed = time.time() - started
        out[name] = {"best_scores": best, "seconds": round(elapsed, 1),
                     "instead": dict(others.most_common(3))}
        rate = np.mean(np.array(best) >= config.BBOX_THR) * 100 if best else 0
        print(f"### [{detector}] [{i}/{len(videos)}] {name} : {len(best)} frames, "
              f"personne {rate:.1f}% ({elapsed / max(len(best), 1):.2f} s/frame)",
              flush=True)
    return out


def rates(scores):
    scores = np.asarray(scores)
    return {t: float(np.mean(scores >= t) * 100) if len(scores) else 0.0 for t in THRESHOLDS}


def report(results, videos_order, n_frames):
    """Texte du bilan comparatif."""
    thr = config.BBOX_THR
    dets = list(results)
    lines = [f"COMPARAISON DES DETECTEURS - {datetime.now():%Y-%m-%d %H:%M}",
             f"{len(videos_order)} video(s), "
             f"{'toutes les frames' if not n_frames else f'{n_frames} frames par video'} ; "
             f"seuil du pipeline BBOX_THR = {thr} ; CLAHE = {config.USE_CLAHE}", ""]

    # 1. Total, toutes videos confondues
    lines.append("1. TOTAL (toutes les frames de toutes les videos)")
    lines.append(f"   {'detecteur':<17}" + "".join(f" >={t:<5}" for t in THRESHOLDS)
                 + "  score med  sauvees*   s/frame  videos <50%**")
    summary = {}
    ref = results.get(REFERENCE)
    for det in dets:
        scores = np.concatenate([np.asarray(v["best_scores"]) for v in results[det].values()]
                                or [np.zeros(0)])
        n = len(scores)
        secs = sum(v["seconds"] for v in results[det].values())
        weak = sum(np.mean(np.asarray(v["best_scores"]) >= thr) < 0.5
                   for v in results[det].values() if v["best_scores"])
        saved = ""
        if ref is not None and det != REFERENCE:
            gained = lost = total = 0
            for name, v in results[det].items():
                a = np.asarray(ref.get(name, {}).get("best_scores", []))
                b = np.asarray(v["best_scores"])
                m = min(len(a), len(b))
                gained += int(np.sum((b[:m] >= thr) & (a[:m] < thr)))
                lost += int(np.sum((b[:m] < thr) & (a[:m] >= thr)))
                total += m
            saved = f"+{gained / max(total, 1) * 100:.1f}/-{lost / max(total, 1) * 100:.1f}%"
        r = rates(scores)
        summary[det] = r[thr]
        lines.append(f"   {det:<17}" + "".join(f" {r[t]:5.1f}%" for t in THRESHOLDS)
                     + f"  {float(np.median(scores)) if n else 0:9.2f}  {saved:>9}"
                     f"  {secs / max(n, 1):8.2f}  {weak:>6}")
    lines.append(f"   *  frames ou ce detecteur trouve une personne (>= {thr}) et "
                 f"{REFERENCE} non (+), et l'inverse (-)")
    lines.append(f"   ** videos ou une personne est trouvee sur moins de 50% des frames")
    lines.append("")

    # 2. Par video, au seuil du pipeline
    lines.append(f"2. PAR VIDEO : % de frames avec une personne >= {thr} (* = meilleur)")
    width = max([len(n) for n in videos_order] + [5])
    lines.append(f"   {'video':<{width}}" + "".join(f"  {d[:15]:>15}" for d in dets))
    for name in videos_order:
        vals = [rates(results[d][name]["best_scores"])[thr] if name in results[d] else None
                for d in dets]
        top = max((v for v in vals if v is not None), default=None)
        cells = "".join(
            f"  {'-':>15}" if v is None else
            f"  {('*' if v == top and len(dets) > 1 else '') + f'{v:.1f}%':>15}"
            for v in vals)
        lines.append(f"   {name:<{width}}{cells}")
    lines.append("")

    # 3. Ce qui est vu a la place d'une personne
    seen = []
    for det in dets:
        c = Counter()
        for v in results[det].values():
            c.update(v["instead"])
        if c:
            seen.append(f"   {det:<17} " + ", ".join(f"{k} ({n} fr.)"
                                                    for k, n in c.most_common(4)))
    if seen:
        lines.append("3. VU A LA PLACE D'UNE PERSONNE (frames sans personne, autre classe >= 0.1)")
        lines += seen
        lines.append("")

    # 4. Verdict
    if summary:
        ranking = sorted(summary, key=summary.get, reverse=True)
        lines.append("4. VERDICT (au seuil du pipeline)")
        for k, det in enumerate(ranking, start=1):
            lines.append(f"   {k}. {det:<17} {summary[det]:5.1f}% des frames")
        best = ranking[0]
        lines.append(f"   -> DETECTOR = \"{best}\" dans pose_estimation_dossier.py")
        low = rates(np.concatenate([np.asarray(v["best_scores"])
                                    for v in results[best].values()]))
        if low[0.05] - low[thr] > 10:
            lines.append(f"   Note : {best} trouve une personne sur {low[0.05]:.0f}% des "
                         f"frames a 0.05 contre {low[thr]:.0f}% a {thr} : beaucoup de "
                         f"boites faibles. Si c'est bien le bebe (a verifier sur une "
                         f"video, ce peut etre du bruit), un seuil plus bas aiderait.")
    return "\n".join(lines)


def save(out_dir, text, results, n_frames):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "comparaison_detecteurs.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(out_dir, "comparaison_detecteurs.json"), "w", encoding="utf-8") as f:
        json.dump({"bbox_thr": config.BBOX_THR, "n_frames": n_frames or "all",
                   "results": results}, f)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("entree", help="video ou dossier de videos")
    parser.add_argument("--sortie", default=OUTPUT_DIR,
                        help=f"dossier du bilan (defaut : {OUTPUT_DIR})")
    parser.add_argument("--detecteurs", nargs="+", default=list(P.DETECTORS),
                        choices=list(P.DETECTORS))
    parser.add_argument("--frames", type=int, default=0,
                        help="frames par video, reparties (0 = toutes, defaut)")
    parser.add_argument("--recursive", action="store_true", help="inclure les sous-dossiers")
    args = parser.parse_args()

    if not os.path.exists(args.entree):
        raise SystemExit(f"### [ARRET] introuvable : {args.entree}\n"
                         f"###         donner le chemin reel d'une video ou d'un dossier, "
                         f"entre guillemets")
    input_dir = args.entree if os.path.isdir(args.entree) else os.path.dirname(args.entree)
    videos = (P.list_videos(args.entree, args.recursive) if os.path.isdir(args.entree)
              else [args.entree])
    if not videos:
        raise SystemExit(f"### aucune video dans {args.entree}")
    names = [os.path.relpath(v, input_dir) for v in videos]
    print(f"### {len(videos)} video(s), detecteurs : {', '.join(args.detecteurs)}")

    results = {}
    started = time.time()
    for detector in args.detecteurs:
        print(f"\n{'=' * 70}\n### DETECTEUR {detector}\n{'=' * 70}", flush=True)
        try:
            results[detector] = run_detector(detector, videos, input_dir, args.frames)
        except Exception as exc:
            print(f"### [ECHEC] {detector} : {exc}")
            continue
        save(args.sortie, report(results, names, args.frames), results, args.frames)

    text = report(results, names, args.frames) if results else "Aucun detecteur n'a tourne."
    save(args.sortie, text, results, args.frames)
    print(f"\n{text}\n\n### Duree totale : {(time.time() - started) / 3600:.1f} h")
    print(f"### Bilan : {os.path.abspath(os.path.join(args.sortie, 'comparaison_detecteurs.txt'))}")


if __name__ == "__main__":
    main()
