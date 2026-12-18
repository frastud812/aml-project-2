# Parte 2, passo 1: stima della posa sulle viste di training escluse dallo splat.
#
# PERCHE'
# Lo splat del passo 0 e' addestrato su 168 delle 210 viste di training. Le 42 viste escluse sono foto sane che lo
# splat non ha mai visto, come le immagini di test, ma di cui conosciamo la posa vera (la posizione e l'orientamento
# della camera di Blender che le ha renderizzate). Su ognuna facciamo quello che SplatPose fa su un'immagine di
# test, e confrontiamo il risultato con la posa vera.
#
# COSA FA, PER OGNI VISTA ESCLUSA
#   1. Posa grossolana: LoFTR sceglie, tra le 168 viste di training dello splat, quella piu' simile alla foto.
#      La sua posa e' il punto di partenza.
#   2. Raffinamento: k passi di discesa del gradiente che correggono la posa finche' il render somiglia alla foto.
#      Il risultato e' la posa stimata; il render a questa posa e' il "reference" che SplatPose userebbe al test.
#   3. Render alla posa vera: il render dello splat (addestrato sulle 168 viste) con la camera virtuale messa
#      esattamente dove stava la camera di Blender che ha fatto la foto, cioe' alla posa vera scritta in
#      transforms_train.json (e copiata in split.json). Inquadra la stessa scena della foto dallo stesso punto di
#      vista, ma e' disegnato dallo splat invece che da Blender. Il nome del file e' train_XXX_gt.png: "gt"
#      (ground truth) si riferisce alla posa, non all'immagine.
#      Abbiamo quindi tre immagini, che differiscono per il modello dell'oggetto e per la camera:
#        foto                    mesh originale (Blender)   posa vera
#        render alla posa vera   splat                      posa vera
#        reference               splat                      posa stimata
#      Confrontandole a coppie cambia una sola cosa alla volta, e questo separa i due errori che finiscono nel
#      reference:
#        - confronto foto - render alla posa vera: stessa camera, cambia solo il modello. Le differenze vengono
#          dallo splat, che non e' perfetto --> errore di RICOSTRUZIONE.
#        - confronto render alla posa vera - reference: stesso splat, cambia solo la camera. Le differenze vengono
#          dalla posa sbagliata --> errore di POSA.
#        - confronto foto - reference: cambiano entrambe le cose. E' il rumore TOTALE, quello che SplatPose vede
#          davvero al test e che vedra' il detector della parte 3.
#      Al test il render alla posa vera non si puo' fare, perche' la posa vera e' proprio quello che SplatPose
#      cerca di stimare. Le viste escluse sono come immagini di test (lo splat non le ha mai viste), ma in piu' ne
#      conosciamo la posa vera: per questo permettono di separare i due errori.
#   4. Errori di posa (grossolana e stimata rispetto alla vera) e PSNR dei tre confronti.
# I passi 1 e 2 usano lo stesso codice di pose_estimation.py (main_pose_estimation).
#
# USO (dalla cartella del repo)
#   python splat_editing/heldout_poses.py -c <nome_classe> -splat_dir <cartella dello splat> -out <cartella di uscita>
#
# FILE PRODOTTI, per ogni vista (es. train_007)
#   train_007_ref.png   render alla posa stimata (il reference)
#   train_007_gt.png    render alla posa vera
#   train_007_panel.png pannello di controllo: foto, i due render e la differenza, con errori e PSNR (save_panel)
#   train_007.json      pose, errori, PSNR e tempo; scritto per ultimo, segnala che la vista e' completa
#
# heldout_poses.csv, con una riga per vista e queste colonne:
#
#   view                 nome della vista esclusa (train_XXX)
#   index                posizione della vista in transforms_train.json
#   coarse_view          vista di training scelta da LoFTR come posa di partenza
#   coarse_rot_deg       errore di orientamento della posa grossolana, in gradi
#   coarse_center_dist   distanza tra la camera della posa grossolana e quella vera, in unita' della scena
#   rot_deg              errore di orientamento della posa stimata (dopo il raffinamento), in gradi
#   center_dist          distanza tra la camera della posa stimata e quella vera, in unita' della scena
#   psnr_photo_gt        PSNR del confronto foto - render alla posa vera (errore di ricostruzione), immagine intera
#   psnr_gt_ref          PSNR del confronto render alla posa vera - reference (errore di posa), immagine intera
#   psnr_photo_ref       PSNR del confronto foto - reference (rumore totale), immagine intera
#   psnr_obj_*           gli stessi tre PSNR calcolati solo sui pixel dell'oggetto (sfondo bianco escluso)
#   paper_*              errori calcolati come in evaluate_pose_estimation, per il confronto con la Tabella 4
#                        del paper (vedi paper_errors)
#   rt_rigidity_dev      quanto la correzione stimata dal raffinamento si discosta da una rotazione pura
#   check_max_diff       controllo delle conversioni tra convenzioni (deve essere vicino a 0)
#   time_ms              tempo del raffinamento, in millisecondi (LoFTR escluso)
import os
import sys
import csv
import json
import argparse

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)   # per importare i moduli del repo anche lanciando lo script da questa cartella


# =================================================================================================================
# POSE DELLA CAMERA
#
# La posa di una camera dice dove si trova e dove guarda. Si scrive come una matrice 4x4 [R | t] che trasforma
# punti 3D da un sistema di riferimento all'altro: la parte 3x3 R e' una rotazione (l'orientamento), la colonna t
# una traslazione. Nel codice compaiono due versioni, una l'inversa dell'altra:
#   c2w (camera -> mondo): porta i punti dal sistema della camera a quello della scena. Le sue colonne dicono come
#       sono orientati gli assi della camera nella scena, e t e' la posizione della camera.
#   w2c (mondo -> camera): l'inversa. Porta i punti della scena nel sistema della camera; e' quella che serve per
#       disegnare l'immagine.
#
# Le convenzioni in gioco sono tre:
#   - Blender (transforms.json di MAD-Sim): c2w, con la camera che guarda lungo -z e la y verso l'alto.
#   - 3DGS: w2c, con la camera che guarda lungo +z e la y verso il basso. Per passare da
#     Blender al 3DGS si invertono gli assi y e z della camera e si inverte la matrice (blender_to_w2c). La classe
#     Camera del renderer riceve R = w2c[:3, :3].T e T = w2c[:3, 3].
#   - Raffinamento di SplatPose: la camera resta FERMA alla posa grossolana e si muovono le gaussiane, con una
#     trasformazione (R_t, T_t) che e' l'unica cosa ottimizzata: x' = R_t^T x + T_t (in DiffGaussianModel,
#     xyz @ R + T). Vedere la scena spostata da una camera ferma equivale a vedere la scena ferma da una camera
#     spostata: la posa stimata e' quindi w2c_grossolana @ [R_t^T | T_t] (refined_w2c).
# =================================================================================================================

def blender_to_w2c(c2w_blender):
    # Da posa di Blender (c2w) a posa del 3DGS (w2c): stesse operazioni di readCamerasFromTransforms
    # (gaussian_splatting/scene/dataset_readers.py) e di pose_estimation.py.
    c2w = np.array(c2w_blender, dtype=np.float64)
    c2w[:3, 1:3] *= -1          # assi y e z della camera invertiti: da convenzione Blender a convenzione 3DGS
    return np.linalg.inv(c2w)   # da camera -> mondo a mondo -> camera


def refined_w2c(w2c_init, R_t, T_t):
    # Posa stimata: la camera della posa grossolana, che durante il raffinamento resta ferma, composta con lo
    # spostamento (R_t, T_t) applicato alle gaussiane. Un punto x della scena ferma finisce prima in
    # x' = R_t^T x + T_t e poi nel sistema della camera grossolana.
    move = np.eye(4)
    move[:3, :3] = np.asarray(R_t, dtype=np.float64).T
    move[:3, 3] = np.asarray(T_t, dtype=np.float64)
    return w2c_init @ move


# =================================================================================================================
# ERRORI DI POSA
#
# Una posa ha due componenti, e per ognuna misuriamo l'errore rispetto alla posa vera:
#   - orientamento: dove guarda la camera. L'errore e' l'angolo della rotazione che porta l'orientamento stimato su
#     quello vero (rotation_error_deg), in gradi. 0 = orientamento identico; 180 = camera girata di mezzo giro.
#   - posizione: dove si trova la camera. L'errore e' la distanza tra le due posizioni (center_distance), nelle
#     unita' della scena. Per avere una scala: l'oggetto e' alto circa 1.6 unita' e le camere di MAD-Sim sono a
#     circa 3.3-3.5 unita' dal centro dell'oggetto.
#
# Attenzione: la R_t stimata dal raffinamento non e' una rotazione esatta. camera_transf (utils_pose_est.py) la
# costruisce con la formula di Rodrigues, R = I + sin(theta) K + (1 - cos(theta)) K^2 con K costruita dall'asse w,
# ma w non e' normalizzato: R contiene anche una piccolissima deformazione (valori singolari ~0.9998 invece di 1).
# Sulle immagini non si vede, ma l'angolo calcolato dalla traccia di R e' sensibilissimo a questa deformazione
# (0.02% di deformazione -> oltre 1 grado di "errore" che non esiste). Per questo, prima di misurare un angolo, si
# prende la rotazione esatta piu' vicina (nearest_rotation).
# =================================================================================================================

def nearest_rotation(M):
    # Rotazione esatta piu' vicina a M: con la SVD M = U S V^T, si sostituiscono i valori singolari S con 1.
    U, _, Vt = np.linalg.svd(M)
    if np.linalg.det(U @ Vt) < 0:   # evita una riflessione (determinante -1), che non e' una rotazione
        U[:, -1] *= -1
    return U @ Vt


def rigidity_deviation(M):
    # Quanto M si discosta da una rotazione pura: massimo scarto dei valori singolari da 1 (0 = rotazione esatta).
    return float(np.abs(np.linalg.svd(np.asarray(M, dtype=np.float64), compute_uv=False) - 1).max())


def rotation_error_deg(w2c_a, w2c_b):
    # Angolo tra gli orientamenti di due camere. R = R_a R_b^T e' la rotazione che porta b su a; per una rotazione
    # di angolo theta vale trace(R) = 1 + 2 cos(theta), da cui theta.
    R = nearest_rotation(w2c_a[:3, :3]) @ nearest_rotation(w2c_b[:3, :3]).T
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def camera_center(w2c):
    # Posizione della camera nella scena: l'origine del sistema della camera riportata nel mondo, cioe' la
    # traslazione di c2w = inversa di w2c. L'inversa completa vale anche se la parte 3x3 non e' una rotazione esatta.
    return np.linalg.inv(w2c)[:3, 3]


def center_distance(w2c_a, w2c_b):
    # Distanza tra le posizioni di due camere, nelle unita' della scena.
    return float(np.linalg.norm(camera_center(w2c_a) - camera_center(w2c_b)))


def pose_errors(result):
    # Errori di orientamento e di posizione della posa grossolana e di quella stimata, ricalcolati dalle pose
    # salvate nel .json della vista.
    w2c_gt, w2c_est = np.array(result["w2c_gt"]), np.array(result["w2c_est"])
    w2c_coarse = blender_to_w2c(result["c2w_coarse"])
    return {"coarse_rot_deg": rotation_error_deg(w2c_coarse, w2c_gt),
            "coarse_center_dist": center_distance(w2c_coarse, w2c_gt),
            "rot_deg": rotation_error_deg(w2c_est, w2c_gt),
            "center_dist": center_distance(w2c_est, w2c_gt),
            "rt_rigidity_dev": rigidity_deviation(result["R"])}


def paper_errors(c2w_gt, c2w_coarse, R_t, T_t):
    """Errori calcolati come in evaluate_pose_estimation (pose_estimation.py), il codice degli autori per la
    Tabella 4 del paper. Servono solo al confronto con i valori pubblicati.

    Le rotazioni sono confrontate come quaternioni q (4 numeri che descrivono una rotazione):
      paper_*_rot, paper_rot_phi2   arccos(|q_vero . q_stimato|) = META' dell'angolo di rotazione, in radianti
                                    (pi/2 = 1.5708 corrisponde a 180 gradi);
      paper_rot_phi1                min(|q_vero - q_stimato|, |q_vero + q_stimato|), circa meta' dell'angolo per
                                    errori piccoli;
      paper_*_trans                 distanza tra le traslazioni, nelle unita' della scena.
    La posa stimata e' costruita come nel loro codice, applicando (R_t, T_t) alla posa grossolana di Blender."""
    import torch
    from utils_pose_est import matrix_to_quaternion
    gt = torch.tensor(c2w_gt, dtype=torch.float32)
    init = torch.tensor(c2w_coarse, dtype=torch.float32)
    gt_quat = torch.nn.functional.normalize(matrix_to_quaternion(gt[:3, :3]), dim=0)
    init_quat = torch.nn.functional.normalize(matrix_to_quaternion(init[:3, :3]), dim=0)
    estimation = torch.eye(4)
    estimation[:3, :3] = torch.tensor(R_t, dtype=torch.float32)
    estimation[:3, 3] = torch.tensor(T_t, dtype=torch.float32)
    est = estimation @ init
    est_quat = torch.nn.functional.normalize(matrix_to_quaternion(est[:3, :3]), dim=0)
    dot = torch.abs(torch.dot(gt_quat, est_quat)).clamp(max=1.0)
    return {
        "paper_coarse_trans": float(torch.linalg.norm(gt[:3, 3] - init[:3, 3])),
        "paper_coarse_rot": float(torch.arccos(torch.abs(torch.dot(gt_quat, init_quat)).clamp(max=1.0))),
        "paper_trans": float(torch.linalg.norm(gt[:3, 3] - est[:3, 3])),
        "paper_rot_phi1": float(min(torch.linalg.norm(gt_quat - est_quat), torch.linalg.norm(gt_quat + est_quat))),
        "paper_rot_phi2": float(torch.arccos(dot)),
    }


# =================================================================================================================
# PSNR
#
# Il PSNR misura quanto due immagini sono simili: PSNR = -10 log10(MSE), con i pixel in [0, 1]. Piu' e' alto, piu'
# le immagini sono simili; +10 dB = errore quadratico medio 10 volte piu' piccolo. Sull'immagine intera e'
# gonfiato dallo sfondo bianco mentre con object_only si usano solo i pixel dove almeno una delle
# due immagini non e' bianca, cioe' dove c'e' l'oggetto.
# =================================================================================================================

def psnr(a, b, object_only=False):
    # a, b: array float in [0, 1], forma 3 x H x W
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if object_only:
        mask = ((a < 0.99) | (b < 0.99)).any(axis=0)
        a, b = a[:, mask], b[:, mask]
    mse = float(np.mean((a - b) ** 2))
    return float('inf') if mse == 0 else float(-10 * np.log10(mse))


# =================================================================================================================
# FILE DI USCITA
# =================================================================================================================

def view_number(file_path):
    # Numero della vista dal nome del file: './train/train_007' (MAD-Sim_3dgs) o './train/good/7.png' (MAD-Sim) -> 7.
    # Le viste si abbinano per numero, cosi' foto e pose non dipendono dall'ordine in cui sono elencate.
    name = os.path.basename(file_path).split(".")[0]
    return int(name.split("_")[-1])


CSV_FIELDS = ["view", "index", "coarse_view", "coarse_rot_deg", "coarse_center_dist", "rot_deg", "center_dist",
              "psnr_photo_gt", "psnr_photo_ref", "psnr_gt_ref", "psnr_obj_photo_gt", "psnr_obj_photo_ref",
              "psnr_obj_gt_ref", "paper_coarse_trans", "paper_coarse_rot", "paper_trans", "paper_rot_phi1",
              "paper_rot_phi2", "rt_rigidity_dev", "check_max_diff", "time_ms"]


def write_csv(out_dir, names):
    # Raccoglie i .json delle viste in heldout_poses.csv. Gli errori di posa vengono ricalcolati dalle pose salvate
    # (e aggiornati nei .json): cosi' una correzione della misura vale anche per le viste elaborate in un run
    # precedente, senza rifare la stima della posa.
    rows = []
    for name in names:
        path = os.path.join(out_dir, name + ".json")
        with open(path) as f:
            result = json.load(f)
        result.update(pose_errors(result))
        with open(path, "w") as f:
            json.dump(result, f, indent=2)
        rows.append(result)
    with open(os.path.join(out_dir, "heldout_poses.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# =================================================================================================================
# PANNELLO DI CONTROLLO
#
# Un'immagine per vista che riassume tutto: in alto la foto, il render alla posa vera, il reference e la differenza
# tra foto e reference; sotto gli errori di posa e i PSNR dei tre confronti.
# Il pannello serve solo a guardare i risultati: i dati restano nei due PNG e nel .json.
# =================================================================================================================

FAILED_ROT_DEG = 10   # sopra questo errore di orientamento (gradi) la stima della posa e' considerata fallita


def save_panel(photo, render_gt, ref, result, path, k=None):
    # photo, render_gt, ref: array H x W x 3 con valori in [0, 1]. result: il dizionario salvato nel .json della
    # vista. Non richiede la GPU: si puo' usare anche su risultati gia' salvati (vedi il notebook).
    from matplotlib.figure import Figure   # Figure e non pyplot: non cambia il backend di matplotlib del notebook

    photo, render_gt, ref = (np.asarray(im, dtype=np.float32)[..., :3] for im in (photo, render_gt, ref))
    failed = result["rot_deg"] > FAILED_ROT_DEG
    images = [photo, render_gt, ref, np.abs(photo - ref).sum(axis=-1)]
    titles = ["foto (Blender, posa vera)", "render alla posa vera (splat)", "reference (splat, posa stimata)",
              "|foto - reference|"]

    fig = Figure(figsize=(16, 5.8))
    axs = fig.subplots(1, 4)
    for ax, im, title in zip(axs, images, titles):
        if im.ndim == 2:
            ax.imshow(im, cmap="inferno", vmin=0, vmax=1.5)   # somma dei 3 canali: 0 = identiche
        else:
            ax.imshow(im)
        ax.set_title(title, fontsize=12)
        ax.axis("off")

    steps = f"{k} passi" if k is not None else "raffinamento"
    header = f"{result['view']}  -  " + (f"POSA FALLITA (orientamento sbagliato di oltre {FAILED_ROT_DEG} gradi)"
                                         if failed else "posa riuscita")
    lines = [
        f"Posa grossolana (LoFTR -> {result['coarse_view']}):  orientamento sbagliato di {result['coarse_rot_deg']:.2f} gradi, "
        f"camera spostata di {result['coarse_center_dist']:.3f}",
        f"Posa stimata ({steps}):  orientamento sbagliato di {result['rot_deg']:.2f} gradi, "
        f"camera spostata di {result['center_dist']:.3f}",
        f"PSNR sull'oggetto:  ricostruzione (foto - render alla posa vera) {result['psnr_obj_photo_gt']:.1f} dB  |  "
        f"posa (render alla posa vera - reference) {result['psnr_obj_gt_ref']:.1f} dB  |  "
        f"totale (foto - reference) {result['psnr_obj_photo_ref']:.1f} dB",
        f"PSNR sull'immagine intera:  ricostruzione {result['psnr_photo_gt']:.1f} dB  |  "
        f"posa {result['psnr_gt_ref']:.1f} dB  |  totale {result['psnr_photo_ref']:.1f} dB",
    ]
    fig.text(0.01, 0.2, header, fontsize=14, fontweight="bold", color="crimson" if failed else "black")
    fig.text(0.01, 0.02, "\n".join(lines), fontsize=11, family="monospace", linespacing=1.6)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.27, wspace=0.03)
    fig.savefig(path, dpi=80)


# =================================================================================================================
# PROGRAMMA PRINCIPALE
# =================================================================================================================

def main():
    parser = argparse.ArgumentParser(description="Stima della posa sulle viste di training escluse dallo splat")
    parser.add_argument("-c", "-classname", required=True, help="classe di MAD-Sim, es. 07Owl")
    parser.add_argument("-splat_dir", required=True, help="cartella dello splat del passo 0 (con split.json)")
    parser.add_argument("-out", required=True, help="cartella in cui salvare i risultati")
    parser.add_argument("-k", type=int, default=175, help="passi di raffinamento della posa")
    parser.add_argument("-gauss_iters", type=int, default=30000, help="iterazioni dello splat da caricare")
    parser.add_argument("-data_dir", default="MAD-Sim/", help="cartella di MAD-Sim")
    args = parser.parse_args()

    # Import qui e non in cima: richiedono la GPU e le estensioni CUDA, mentre le funzioni sopra (errori, PSNR,
    # CSV) si possono usare anche senza, per esempio per ricalcolare il CSV.
    import torch
    from PIL import Image
    from gaussian_splatting.arguments import ModelParams, PipelineParams, get_combined_args
    from gaussian_splatting.gaussian_renderer import render
    from gaussian_splatting.scene import GaussianModel, DiffGaussianModel
    from gaussian_splatting.scene.cameras import Camera
    from gaussian_splatting.utils.loss_utils import l1_loss, ssim
    from utils_pose_est import DefectDataset, pose_retrieval_loftr, camera_transf
    from pose_estimation import rendering_to_uint8

    torch.manual_seed(0)   # camera_transf parte da valori casuali minuscoli: il seed rende il run ripetibile
    os.makedirs(args.out, exist_ok=True)
    splat_path = os.path.join(args.splat_dir, "point_cloud", f"iteration_{args.gauss_iters}", "point_cloud.ply")
    assert os.path.exists(splat_path), f"Splat non trovato: {splat_path}"
    with open(os.path.join(args.splat_dir, "split.json")) as f:
        split = json.load(f)   # quali viste sono nel training dello splat e quali escluse (con la posa vera)

    # --- Foto e pose di training di MAD-Sim, caricate come in main_pose_estimation ---
    # Le foto si caricano come le immagini di test (800 x 800, valori in [0, 1]); le pose sono le c2w di Blender.
    trainset = DefectDataset(args.data_dir, args.c, "train", True, True)
    image_index = {view_number(p): i for i, p in enumerate(trainset.images)}            # numero vista -> foto
    poses = {view_number(fr["file_path"]): np.array(fr["transform_matrix"])             # numero vista -> posa
             for fr in trainset.camera_transforms["frames"]}
    fov = trainset.camera_angle   # campo visivo orizzontale della camera, uguale per tutte le viste

    # La "galleria" di LoFTR: le 168 viste di training dello splat, rimpicciolite a 400 x 400 come nel test.
    # Le viste escluse non ci sono: LoFTR non puo' trovare la vista stessa, come succede al test.
    train_views = [view_number(t["file_path"]) for t in split["train"]]
    gallery = torch.cat([trainset[image_index[v]][0][None] for v in train_views], dim=0)
    gallery = torch.movedim(torch.nn.functional.interpolate(gallery, (400, 400)), 1, 3).numpy()
    gallery_poses = np.stack([poses[v] for v in train_views])
    print(f"LoFTR usa {len(train_views)} viste di training; viste escluse da elaborare: {split['n_heldout']}")

    # --- Impostazioni del renderer, lette da cfg_args dello splat (come in main_pose_estimation) ---
    model_parser = argparse.ArgumentParser(description="Testing script parameters")
    model = ModelParams(model_parser, sentinel=True)
    pipeline = PipelineParams(model_parser)
    model_args = get_combined_args(model_parser, my_cmdline=["-w", "--eval", "-m", args.splat_dir])
    dataset = model.extract(model_args)
    pipeline = pipeline.extract(model_args)
    background = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")   # sfondo bianco, come MAD-Sim

    # Splat "fermo", per i render a una posa data (vera o stimata). Il raffinamento usa invece DiffGaussianModel,
    # che sposta le gaussiane.
    splat = GaussianModel(dataset.sh_degree)
    splat.load_ply(splat_path)

    def camera(w2c, image):
        # Camera del renderer per la posa w2c; image serve solo a dare le dimensioni dell'immagine
        return Camera(colmap_id=0, R=w2c[:3, :3].T, T=w2c[:3, 3], FoVx=fov, FoVy=fov, image=image,
                      gt_alpha_mask=None, image_name="view", uid=0)

    def render_at(w2c, image):
        # Render dello splat fermo dalla posa w2c, con i valori limitati a [0, 1]
        with torch.no_grad():
            return render(camera(w2c, image), splat, pipeline, background)["render"].clamp(0, 1)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    names = []
    for entry in split["heldout"]:
        view = view_number(entry["file_path"])
        name = os.path.basename(entry["file_path"])   # es. train_007
        names.append(name)
        out_json = os.path.join(args.out, name + ".json")
        if os.path.exists(out_json):
            # Ripresa dopo un'interruzione: il .json si scrive per ultimo, quindi questa vista e' gia' completa
            print(f"{name}: gia' elaborata")
            continue

        photo = trainset[image_index[view]][0]   # la foto della vista esclusa: 3 x 800 x 800 in [0, 1]
        c2w_gt = np.array(entry["transform_matrix"])   # la sua posa vera (Blender, c2w)
        assert np.allclose(c2w_gt, poses[view]), f"{name}: la posa di split.json non coincide con quella di MAD-Sim"

        # ---------------------------------------------------------------------------------------------------------
        # 1. Posa grossolana: LoFTR conta le corrispondenze tra la foto e ogni vista della galleria e restituisce
        #    la posa della vista con piu' corrispondenze (codice di main_pose_estimation).
        # ---------------------------------------------------------------------------------------------------------
        obs_img = torch.movedim(torch.nn.functional.interpolate(photo[None], (400, 400)).squeeze(), 0, 2)
        c2w_coarse = pose_retrieval_loftr(gallery * 255, obs_img.numpy() * 255, gallery_poses)
        coarse_view = train_views[int(np.where((gallery_poses == c2w_coarse).all(axis=(1, 2)))[0][0])]
        w2c_coarse = blender_to_w2c(c2w_coarse)
        # R e T della Camera ferma durante il raffinamento
        init = np.eye(4)
        init[:3, :3] = w2c_coarse[:3, :3].T
        init[:3, 3] = w2c_coarse[:3, 3]

        # ---------------------------------------------------------------------------------------------------------
        # 2. Raffinamento (stesso ciclo di main_pose_estimation): la camera resta alla posa grossolana e
        #    camera_transf impara lo spostamento (R_t, T_t) delle gaussiane che rende il render piu' simile alla
        #    foto. Loss = 0.8 L1 + 0.2 (1 - SSIM); learning rate che decresce a ogni passo.
        # ---------------------------------------------------------------------------------------------------------
        start.record()
        c2w_init = torch.from_numpy(init).type(torch.float).to("cuda")
        cam_transf = camera_transf().to("cuda")
        cam_transf.train()
        optimizer = torch.optim.Adam(cam_transf.parameters(), lr=0.001, betas=(0.9, 0.999))
        gaussians = DiffGaussianModel(dataset.sh_degree, c2w_init, cam_transf)
        gaussians.load_ply(splat_path)
        gt_image = photo.to("cuda")
        for iters in range(args.k):
            optimizer.zero_grad()
            cur_view = Camera(colmap_id=123, R=c2w_init[:3, :3].cpu().numpy(), T=c2w_init[:3, 3].cpu().numpy(),
                              FoVx=fov, FoVy=fov, image=photo, gt_alpha_mask=None, image_name="aha", uid=123)
            rendering = render(cur_view, gaussians, pipeline, background)["render"]
            loss = 0.8 * l1_loss(rendering, gt_image) + 0.2 * (1 - ssim(rendering, gt_image))
            loss.backward()
            optimizer.step()
            new_lrate = 0.01 * (0.8 ** ((iters + 1) / 100))
            for param_group in optimizer.param_groups:
                param_group['lr'] = new_lrate
        end.record()
        torch.cuda.synchronize()

        # ---------------------------------------------------------------------------------------------------------
        # 3. Posa stimata e render. (R_t, T_t) e' lo spostamento delle gaussiane usato per l'ultimo render del
        #    ciclo, cioe' per il reference: la posa stimata e' la camera equivalente a quello spostamento.
        # ---------------------------------------------------------------------------------------------------------
        R_t = gaussians.R.detach().cpu().numpy()
        T_t = gaussians.T.detach().cpu().numpy()
        w2c_est = refined_w2c(w2c_coarse, R_t, T_t)
        w2c_gt = blender_to_w2c(c2w_gt)
        ref = rendering.detach().clamp(0, 1)     # il reference, come in main_pose_estimation
        render_est = render_at(w2c_est, photo)   # splat fermo alla posa stimata
        render_gt = render_at(w2c_gt, photo)     # splat fermo alla posa vera
        # Controllo delle conversioni: lo splat fermo visto dalla posa stimata deve dare la stessa immagine del
        # reference, ottenuto spostando le gaussiane. Se le immagini differiscono, la posa stimata e' sbagliata.
        check = float((render_est - ref).abs().max())

        # ---------------------------------------------------------------------------------------------------------
        # 4. Errori e PSNR. P = foto, G = render alla posa vera, F = reference.
        # ---------------------------------------------------------------------------------------------------------
        P, G, F = photo.numpy(), render_gt.cpu().numpy(), ref.cpu().numpy()
        result = {
            "view": name, "index": entry["index"], "coarse_view": f"train_{coarse_view:03d}",
            "psnr_photo_gt": psnr(P, G), "psnr_photo_ref": psnr(P, F), "psnr_gt_ref": psnr(G, F),
            "psnr_obj_photo_gt": psnr(P, G, True), "psnr_obj_photo_ref": psnr(P, F, True),
            "psnr_obj_gt_ref": psnr(G, F, True),
            **paper_errors(c2w_gt, c2w_coarse, R_t, T_t),
            "check_max_diff": check,
            "time_ms": start.elapsed_time(end),
            # Le pose, per ricalcolare gli errori o rifare i render senza ripetere la stima:
            #   c2w_gt, c2w_coarse   posa vera e grossolana (Blender, c2w)
            #   w2c_gt, w2c_est      posa vera e stimata (3DGS, w2c)
            #   c2w_init, R, T       camera ferma del raffinamento e spostamento stimato (formato di pose_cache_k*/)
            "c2w_gt": c2w_gt.tolist(), "c2w_coarse": np.asarray(c2w_coarse).tolist(),
            "w2c_gt": w2c_gt.tolist(), "w2c_est": w2c_est.tolist(),
            "c2w_init": init.tolist(), "R": R_t.tolist(), "T": T_t.tolist(),
        }
        result.update(pose_errors(result))   # errori di orientamento e di posizione

        # ---------------------------------------------------------------------------------------------------------
        # 5. Salvataggio: prima le immagini, per ultimo il .json (segnala che la vista e' completa).
        # ---------------------------------------------------------------------------------------------------------
        Image.fromarray(rendering_to_uint8(ref).permute(1, 2, 0).numpy()).save(os.path.join(args.out, name + "_ref.png"))
        Image.fromarray(rendering_to_uint8(render_gt).permute(1, 2, 0).numpy()).save(os.path.join(args.out, name + "_gt.png"))
        save_panel(P.transpose(1, 2, 0), G.transpose(1, 2, 0), F.transpose(1, 2, 0), result,
                   os.path.join(args.out, name + "_panel.png"), k=args.k)
        with open(out_json, "w") as f:
            json.dump(result, f, indent=2)
        warn = "  ATTENZIONE: controllo delle conversioni fallito" if check > 0.05 else ""
        print(f"{name}: LoFTR -> {result['coarse_view']} ({result['coarse_rot_deg']:.1f} gradi), "
              f"dopo {args.k} passi {result['rot_deg']:.2f} gradi, PSNR foto-reference {result['psnr_photo_ref']:.1f} dB{warn}")

    write_csv(args.out, names)
    print("Risultati in", os.path.join(args.out, "heldout_poses.csv"))


if __name__ == "__main__":
    main()
