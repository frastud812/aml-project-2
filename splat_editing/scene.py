# Parte 2, passo 3: tutto cio' che serve per modificare lo splat di una classe, caricato una volta sola.
#
# load_scene legge i risultati dei passi 0, 1 e 2 e prepara il renderer. E' la parte comune agli script che creano i
# difetti: ognuno di loro contiene solo il proprio modo di modificare le gaussiane.
import os
import json
import math
import argparse
from types import SimpleNamespace

import numpy as np

from splat_editing.heldout_poses import FAILED_ROT_DEG, blender_to_w2c, view_number
from splat_editing.surface import carve

SH_C0 = 0.28209479177387814   # nel .ply il colore e' salvato come (colore - 0.5) / SH_C0


def add_scene_arguments(parser):
    parser.add_argument("-c", "-classname", required=True, help="classe di MAD-Sim, es. 07Owl")
    parser.add_argument("-splat_dir", required=True, help="cartella dello splat del passo 0, con i passi 1 e 2")
    parser.add_argument("-out", required=True, help="cartella in cui salvare i risultati")
    parser.add_argument("-k", type=int, default=175, help="passi di raffinamento usati al passo 1")
    parser.add_argument("-gauss_iters", type=int, default=30000, help="iterazioni dello splat da caricare")
    parser.add_argument("-data_path", default="MAD-Sim_3dgs/", help="cartella con i dati nel formato del 3DGS")
    parser.add_argument("-data_dir", default="MAD-Sim/", help="cartella di MAD-Sim, da cui si leggono le foto")


def load_scene(args):
    # Import qui e non in cima: richiedono la GPU e le estensioni CUDA
    import torch
    from PIL import Image
    from gaussian_splatting.arguments import ModelParams, PipelineParams, get_combined_args
    from gaussian_splatting.gaussian_renderer import render
    from gaussian_splatting.scene import GaussianModel
    from gaussian_splatting.scene.cameras import Camera

    # --- Viste: 168 di training, e le escluse con posa riuscita (nome -> camera vera) ---
    poses_dir = os.path.join(args.splat_dir, f"heldout_poses_k{args.k}")
    with open(os.path.join(args.splat_dir, "split.json")) as f:
        split = json.load(f)
    with open(os.path.join(args.data_path, args.c, "transforms_train.json")) as f:
        transforms = json.load(f)
    poses = {view_number(fr["file_path"]): fr["transform_matrix"] for fr in transforms["frames"]}
    train_w2cs = [blender_to_w2c(poses[view_number(t["file_path"])]) for t in split["train"]]
    heldout = {}
    for t in split["heldout"]:
        name = os.path.basename(t["file_path"])
        with open(os.path.join(poses_dir, name + ".json")) as f:
            if json.load(f)["rot_deg"] <= FAILED_ROT_DEG:
                heldout[name] = blender_to_w2c(t["transform_matrix"])

    # --- Immagini: valori in [0, 1], H x W x 3 ---
    photo_dir = os.path.join(args.data_dir, args.c, "train", "good")
    photo_files = {view_number(p): os.path.join(photo_dir, p) for p in os.listdir(photo_dir) if p.endswith(".png")}

    def load(path):
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255

    def photo(name):                                    # foto vera della vista esclusa
        return load(photo_files[view_number(name)])

    def reference(name):                                # render alla posa stimata da SplatPose (passo 1)
        return load(os.path.join(poses_dir, name + "_ref.png"))

    height, width = photo(next(iter(heldout))).shape[:2]
    fovx = transforms["camera_angle_x"]
    focal = width / (2 * math.tan(fovx / 2))
    fovy = 2 * math.atan(height / (2 * focal))

    # -------------------------------------------------------------------------------------------------------------
    # SPLAT E RENDERER
    # Lo splat e' un elenco di gaussiane. Qui diventa una tabella (gaussians): una riga per gaussiana, con posizione,
    # dimensioni, rotazione, opacita' e colore. Modificare lo splat vuol dire modificare la tabella: per togliere un
    # pezzo (missing) si cancellano righe, per aggiungere una macchia (stain) se ne aggiungono.
    # -------------------------------------------------------------------------------------------------------------
    model_parser = argparse.ArgumentParser(description="Testing script parameters")
    model = ModelParams(model_parser, sentinel=True)
    pipeline = PipelineParams(model_parser)
    model_args = get_combined_args(model_parser, my_cmdline=["-w", "--eval", "-m", args.splat_dir])
    model.extract(model_args)
    pipeline = pipeline.extract(model_args)
    splat = GaussianModel(0)
    splat.load_ply(os.path.join(args.splat_dir, "point_cloud", f"iteration_{args.gauss_iters}", "point_cloud.ply"))

    def tensor(x):
        return torch.tensor(np.asarray(x), dtype=torch.float32, device="cuda")

    def array(x):
        return x.detach().cpu().numpy()

    # La tabella. Il .ply contiene il logaritmo delle dimensioni e il logit dell'opacita': qui si torna ai valori veri,
    # cioe' dimensioni in unita' della scena, opacita' e colore tra 0 e 1.
    gaussians = {"xyz": array(splat._xyz), "scales": np.exp(array(splat._scaling)),
                 "rotation": array(splat._rotation), "opacity": 1 / (1 + np.exp(-array(splat._opacity)[:, 0])),
                 "color": np.clip(0.5 + SH_C0 * array(splat._features_dc)[:, 0], 0, None)}
    with np.load(os.path.join(args.splat_dir, "gaussian_stats", "gaussian_stats.npz")) as stats:
        assert np.allclose(stats["xyz"], gaussians["xyz"], atol=1e-4), "gaussian_stats.npz non e' di questo splat"
        # Misure del passo 2, nello stesso ordine: in quante viste si vede ogni gaussiana, e il suo contributo in pixel
        n_views, contrib = stats["n_views"], stats["contrib_px"]

    def render_at(g, w2c, color, background):
        # E' la "macchina fotografica": disegna una tabella di gaussiane vista da una camera.
        #   g            quali gaussiane disegnare (lo splat originale, quello modificato, ...)
        #   w2c          da dove guardare
        #   color        di che colore disegnare ogni gaussiana: una riga RGB per gaussiana
        #   background   sfondo: 0 = nero, 1 = bianco
        # I colori non devono essere per forza quelli veri. Cambiandoli, la stessa funzione produce:
        #   colori veri, sfondo bianco                               il render normale
        #   bianco per il difetto, nero per il resto, sfondo nero    dove si vede il difetto (serve per la maschera)
        #   bianco per tutte, sfondo nero                            la sagoma: dove c'e' l'oggetto
        # Le parti nascoste sono gia' considerate: se davanti al difetto c'e' un'altra parte dell'oggetto, quella e' nera
        # e lo copre.
        s = GaussianModel(0)
        o = np.clip(g["opacity"], 1e-6, 1 - 1e-6)       # il 3DGS vuole logaritmo delle dimensioni e logit dell'opacita'
        s._xyz, s._rotation = tensor(g["xyz"]), tensor(g["rotation"])
        s._scaling, s._opacity = tensor(np.log(np.maximum(g["scales"], 1e-9))), tensor(np.log(o / (1 - o))[:, None])
        cam = Camera(colmap_id=0, R=w2c[:3, :3].T, T=w2c[:3, 3], FoVx=fovx, FoVy=fovy,
                     image=torch.zeros((3, height, width)), gt_alpha_mask=None, image_name="view", uid=0)
        with torch.no_grad():
            im = render(cam, s, pipeline, tensor([background] * 3), override_color=tensor(color))["render"]
            return array(im.clamp(0, 1).permute(1, 2, 0))

    # -------------------------------------------------------------------------------------------------------------
    # FORMA PIENA DELL'OGGETTO
    # Le gaussiane descrivono l'aspetto dell'oggetto, non dicono se un punto e' dentro o fuori. Per appoggiare una
    # macchia o tagliare un pezzo serve saperlo. Si procede come uno scultore con un blocco di marmo:
    #   1. si parte da un blocco pieno di cubetti (voxel), un po' piu' grande dell'oggetto;
    #   2. si prende la sagoma dell'oggetto vista da una camera di training;
    #   3. un cubetto che cade fuori dalla sagoma non puo' essere oggetto, perche' li' si vede lo sfondo;
    #   4. si ripete per tutte le viste e si tolgono i cubetti che cadono fuori in almeno 2 viste (una vista di tolleranza).
    # Cio' che resta e' solid: una griglia 3D di vero (cubetto pieno) e falso (vuoto).
    # Il lavoro sui cubetti e' in surface.py (carve); qui si preparano le sagome e le misure del blocco.
    # -------------------------------------------------------------------------------------------------------------
    ones = np.ones((len(n_views), 3))                   # bianco per tutte le gaussiane
    silhouettes = [render_at(gaussians, w2c, ones, 0)[..., 0] > 0.5 for w2c in train_w2cs]
    # Angoli del blocco: dove stanno le gaussiane che si vedono, senza le poche isolate lontane dall'oggetto
    low, high = np.percentile(gaussians["xyz"][n_views > 0], [0.1, 99.9], axis=0)
    size = float((high - low).max())                    # lato piu' lungo dell'oggetto
    voxel = size / 320                                  # lato di un cubetto
    solid, origin = carve(silhouettes, train_w2cs, focal, low - 0.03 * size, high + 0.03 * size, voxel)
    print(f"{len(train_w2cs)} viste di training, {len(heldout)} viste escluse con posa riuscita. "
          f"Oggetto: {size:.2f} unita', voxel di {voxel:.4f}")

    # Tutto cio' che serve agli script dei difetti. origin e' l'angolo della griglia: il centro del cubetto (i, j, k)
    # sta nel punto origin + ((i, j, k) + 0.5) * voxel.
    return SimpleNamespace(heldout=heldout, photo=photo, reference=reference, focal=focal, width=width, height=height,
                           gaussians=gaussians, n_views=n_views, contrib=contrib, render_at=render_at, size=size,
                           voxel=voxel, solid=solid, origin=origin)


def save_image(image, path):
    # image in [0, 1]: H x W x 3, oppure H x W per le maschere
    from PIL import Image
    Image.fromarray((np.clip(image, 0, 1) * 255).round().astype(np.uint8)).save(path)
