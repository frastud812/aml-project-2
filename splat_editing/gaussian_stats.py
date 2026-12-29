# Parte 2, passo 2: dimensione e visibilita' delle gaussiane dello splat addestrato su 168 viste.
#
# PERCHE'
# I difetti sintetici si creano modificando le gaussiane dello splat del passo 0. Prima di modificarle servono due
# informazioni:
#   - DIMENSIONE: un difetto non puo' essere piu' dettagliato delle gaussiane che lo compongono. La distribuzione
#     delle dimensioni dice quanto piccola puo' essere una macchia (stain) o una 'sbavatura' (burr).
#   - VISIBILITA': molte gaussiane sono quasi trasparenti o stanno all'interno dell'oggetto. Modificarle non produce
#     un difetto visibile, e quelle interne non sono state vincolate da nessuna foto.
#
# COME SI MISURA LA VISIBILITA'
# Il colore di un pixel p del render e' una somma pesata dei colori delle gaussiane (piu' lo sfondo):
#       C(p) = 'contributo'  = somma su tutte le gaussiane i di  w_i(p) * colore_i
#       w_i(p) = alpha_i(p) * luce_i(p)
# dove:
#   - alpha_i(p) = opacita'_i * sfumatura_i(p) dice quanto la gaussiana 'i' copre il pixel p, presa da sola. La
#     sfumatura vale 1 al centro della gaussiana e scende verso 0 allontanandosi;
#   - luce_i(p) e' la luce che arriva fino alla gaussiana i, cioe' quella lasciata passare da TUTTE le gaussiane che
#     le stanno davanti. Ognuna ne lascia passare una frazione (1 - alpha), e le frazioni si moltiplicano: con due
#     gaussiane davanti, 1 e 2,  luce_i(p) = (1 - alpha_1(p)) * (1 - alpha_2(p)).  Se davanti non c'e' nulla vale 1.
# Il peso w_i(p) sta tra 0 e 1 e dice quanta parte del pixel viene dalla gaussiana i: e' piccolo se la gaussiana e'
# trasparente o se altre la coprono.
#
# Il CONTRIBUTO della gaussiana i in una vista e' la somma dei suoi pesi su tutti i pixel dell'immagine. Esempio: se
# pesa 0.5 in 20 pixel e 0 in tutti gli altri, il suo contributo e' 0.5 * 20 = 10. E' lo stesso contributo di una
# gaussiana che pesa 1 in 10 pixel, cioe' che ne decide da sola il colore: per questo si misura in pixel.
#
# COME SI OTTIENE IL CONTRIBUTO DAL RENDERER
# Il renderer restituisce solo l'immagine, non i pesi. Si fa allora un render apposta per la misura, in cui i colori
# veri dell'oggetto non contano: tutte le gaussiane sono bianche (colore 1) e lo sfondo, cioe' la zona vuota attorno
# all'oggetto, e' nero (0), cosi' non aggiunge nulla alla somma. La misura vale quindi per oggetti di qualsiasi colore.
# Sommando tutti i pixel di questa immagine si ottiene, per la formula di C(p):
#       S = contributo_1 * colore_1 + contributo_2 * colore_2 + ...
# Il contributo della gaussiana i e' quindi il numero che moltiplica il suo colore, cioe' la derivata di S rispetto a
# colore_i: dice di quanto cambia l'immagine se si cambia il colore di quella gaussiana. PyTorch calcola le derivate
# per tutte le gaussiane insieme con un solo backward. Per ogni vista bastano quindi un render e un backward; lo splat
# non viene modificato.
#
#
# USO (dalla cartella del repo)
#   python splat_editing/gaussian_stats.py -c <nome_classe> -splat_dir <cartella dello splat> -out <cartella di uscita>
#
# FILE PRODOTTI
#   gaussian_stats.npz    un valore per gaussiana, nello stesso ordine di point_cloud.ply:
#       xyz               posizione del centro (N x 3)
#       scales            dimensione lungo i tre assi, dal piu' lungo al piu' corto (N x 3), in unita' della scena.
#                         E' la deviazione standard: a occhio la gaussiana appare larga circa 2-4 volte tanto
#       opacity           opacita', da 0 a 1
#       contrib_px        contributo totale sulle viste di training, in pixel
#       contrib_max_px    contributo nella vista in cui la gaussiana si vede di piu', in pixel
#       n_views           numero di viste di training in cui contribuisce per almeno min_px pixel
#   visibility_map.png    lo splat da quattro viste: render normale e gaussiane colorate per n_views
#   summary.json          parametri, geometria delle camere e controllo della misura; scritto per ultimo, segnala che
#                         il calcolo e' completo
import os
import sys
import json
import math
import argparse

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)   # per importare i moduli del repo anche lanciando lo script da questa cartella

from splat_editing.heldout_poses import blender_to_w2c, view_number


def spread_views(centers, n):
    # Sceglie n viste ben distribuite attorno all'oggetto: parte dalla prima e aggiunge ogni volta la camera piu'
    # lontana da quelle gia' scelte. Serve solo alle immagini di controllo.
    chosen = [0]
    while len(chosen) < min(n, len(centers)):
        dist = np.linalg.norm(centers[:, None] - centers[chosen][None], axis=-1).min(axis=1)
        chosen.append(int(dist.argmax()))
    return chosen


def save_visibility_map(normal, colored, names, n_views_max, n_train, path):
    # Crea un'immagina con:
    # - sopra il render normale,
    # - sotto lo stesso render con ogni gaussiana colorata in base a n_views.
    from matplotlib.figure import Figure
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    fig = Figure(figsize=(4 * len(names) + 1, 8), layout="constrained")
    axs = fig.subplots(2, len(names), squeeze=False)
    for c, name in enumerate(names):
        axs[0, c].imshow(normal[c])
        axs[0, c].set_title(name)
        axs[1, c].imshow(colored[c])
        for ax in axs[:, c]:
            ax.axis("off")
    fig.colorbar(ScalarMappable(Normalize(0, n_views_max), "viridis"), ax=axs[1, :].tolist(), shrink=0.8, extend="max",
                 label=f"viste di training in cui si vede (su {n_train})")
    fig.savefig(path, dpi=80)


def main():
    parser = argparse.ArgumentParser(description="Dimensione e visibilita' delle gaussiane di uno splat")
    parser.add_argument("-c", "-classname", required=True, help="classe di MAD-Sim, es. 07Owl")
    parser.add_argument("-splat_dir", required=True, help="cartella dello splat del passo 0 (con split.json)")
    parser.add_argument("-out", required=True, help="cartella in cui salvare i risultati")
    parser.add_argument("-min_px", type=float, default=1.0,
                        help="contributo minimo, in pixel, per dire che una gaussiana si vede in una vista")
    parser.add_argument("-gauss_iters", type=int, default=30000, help="iterazioni dello splat da caricare")
    parser.add_argument("-data_path", default="MAD-Sim_3dgs/", help="cartella con i dati nel formato del 3DGS")
    args = parser.parse_args()

    # Import qui e non in cima: richiedono la GPU e le estensioni CUDA
    import torch
    from matplotlib import colormaps
    from PIL import Image
    from gaussian_splatting.arguments import ModelParams, PipelineParams, get_combined_args
    from gaussian_splatting.gaussian_renderer import render
    from gaussian_splatting.scene import GaussianModel
    from gaussian_splatting.scene.cameras import Camera

    os.makedirs(args.out, exist_ok=True)
    splat_path = os.path.join(args.splat_dir, "point_cloud", f"iteration_{args.gauss_iters}", "point_cloud.ply")
    assert os.path.exists(splat_path), f"Splat non trovato: {splat_path}"

    # -------------------------------------------------------------------------------------------------------------
    # 1. Le viste di training dello splat: split.json dice quali sono, transforms_train.json ne contiene le pose.
    #    Si abbinano per numero, e le camere sono le stesse usate dal 3DGS durante il training.
    # -------------------------------------------------------------------------------------------------------------
    with open(os.path.join(args.splat_dir, "split.json")) as f:
        split = json.load(f)
    class_dir = os.path.join(args.data_path, args.c)
    with open(os.path.join(class_dir, "transforms_train.json")) as f:
        transforms = json.load(f)
    poses = {view_number(fr["file_path"]): fr["transform_matrix"] for fr in transforms["frames"]}
    names = [os.path.basename(t["file_path"]) for t in split["train"]]
    w2cs = [blender_to_w2c(poses[view_number(t["file_path"])]) for t in split["train"]]
    centers = np.stack([np.linalg.inv(w2c)[:3, 3] for w2c in w2cs])   # posizioni delle camere

    width, height = Image.open(os.path.join(class_dir, split["train"][0]["file_path"] + ".png")).size
    fovx = transforms["camera_angle_x"]
    focal = width / (2 * math.tan(fovx / 2))        # lunghezza focale in pixel
    fovy = 2 * math.atan(height / (2 * focal))

    # -------------------------------------------------------------------------------------------------------------
    # 2. Lo splat e le impostazioni del renderer, lette da cfg_args (come in heldout_poses.py).
    # -------------------------------------------------------------------------------------------------------------
    model_parser = argparse.ArgumentParser(description="Testing script parameters")
    model = ModelParams(model_parser, sentinel=True)
    pipeline = PipelineParams(model_parser)
    model_args = get_combined_args(model_parser, my_cmdline=["-w", "--eval", "-m", args.splat_dir])
    dataset = model.extract(model_args)
    pipeline = pipeline.extract(model_args)
    splat = GaussianModel(dataset.sh_degree)
    splat.load_ply(splat_path)

    xyz = splat.get_xyz.detach().cpu().numpy()
    scales = -np.sort(-splat.get_scaling.detach().cpu().numpy(), axis=1)   # dal piu' lungo al piu' corto
    opacity = splat.get_opacity.detach().cpu().numpy()[:, 0]
    n = len(xyz)
    print(f"{n} gaussiane, {len(names)} viste di training, immagini {width} x {height}")

    black = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")
    white = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")

    def camera(w2c):
        # l'immagine serve alla classe Camera solo per le dimensioni
        return Camera(colmap_id=0, R=w2c[:3, :3].T, T=w2c[:3, 3], FoVx=fovx, FoVy=fovy,
                      image=torch.zeros((3, height, width)), gt_alpha_mask=None, image_name="view", uid=0)

    # -------------------------------------------------------------------------------------------------------------
    # 3. Il contributo di ogni gaussiana in ogni vista. Tutte le gaussiane hanno colore 1 e lo sfondo e' nero: ogni
    #    pixel del render vale quindi la somma dei pesi w_i(p). Il gradiente della somma dei pixel (un solo canale)
    #    rispetto ai colori e' il contributo di ogni gaussiana.
    #    Controllo: la somma dei contributi di tutte le gaussiane deve essere uguale alla somma dei pixel del render.
    # -------------------------------------------------------------------------------------------------------------
    contrib = np.zeros(n)
    contrib_max = np.zeros(n)
    n_views = np.zeros(n, dtype=np.int32)
    check = 0.0
    for i, w2c in enumerate(w2cs):
        colors = torch.ones((n, 3), dtype=torch.float32, device="cuda", requires_grad=True)
        total = render(camera(w2c), splat, pipeline, black, override_color=colors)["render"][0].sum()
        grad, = torch.autograd.grad(total, colors)
        px = grad[:, 0].detach().cpu().numpy().astype(np.float64)   # contributo in questa vista, in pixel

        contrib += px
        contrib_max = np.maximum(contrib_max, px)
        n_views += px >= args.min_px
        check = max(check, abs(px.sum() - total.item()) / max(total.item(), 1e-9))
        if (i + 1) % 20 == 0 or i + 1 == len(w2cs):
            print(f"{i + 1}/{len(w2cs)} viste")
    warn = "" if check < 0.01 else "  ATTENZIONE: i contributi non tornano con il render"
    print(f"Controllo: differenza relativa massima tra somma dei contributi e somma dei pixel = {check:.1e}{warn}")
    print(f"Gaussiane visibili (almeno {args.min_px:g} pixel) in almeno una vista: {(n_views > 0).sum()} su {n}")

    # -------------------------------------------------------------------------------------------------------------
    # 4. Immagini di controllo: lo splat normale e con le gaussiane colorate per numero di viste in cui si vedono.
    # -------------------------------------------------------------------------------------------------------------
    #    La scala dei colori si ferma al 99-esimo percentile: poche gaussiane grandi e tenui si vedono da quasi tutte
    #    le viste e schiaccerebbero tutte le altre verso il fondo scala.
    n_views_max = max(float(np.percentile(n_views[n_views > 0], 99)), 1) if (n_views > 0).any() else 1
    vis_color = torch.tensor(colormaps["viridis"](np.minimum(n_views / n_views_max, 1))[:, :3], dtype=torch.float32,
                             device="cuda")
    normal, colored, shown = [], [], spread_views(centers, 4)
    with torch.no_grad():
        for i in shown:
            for images, color in [(normal, None), (colored, vis_color)]:
                im = render(camera(w2cs[i]), splat, pipeline, white, override_color=color)["render"]
                images.append(im.clamp(0, 1).permute(1, 2, 0).cpu().numpy())
    save_visibility_map(normal, colored, [names[i] for i in shown], n_views_max, len(names),
                        os.path.join(args.out, "visibility_map.png"))

    # -------------------------------------------------------------------------------------------------------------
    # 5. Salvataggio. Focale e distanza delle camere servono a convertire le dimensioni in pixel: una gaussiana di
    #    dimensione s, a distanza d dalla camera, e' grande circa s * focale / d pixel.
    # -------------------------------------------------------------------------------------------------------------
    np.savez_compressed(os.path.join(args.out, "gaussian_stats.npz"),
                        xyz=xyz.astype(np.float32), scales=scales.astype(np.float32),
                        opacity=opacity.astype(np.float32), contrib_px=contrib.astype(np.float32),
                        contrib_max_px=contrib_max.astype(np.float32), n_views=n_views)
    summary = {
        "classname": args.c, "n_gaussians": n, "n_train_views": len(names), "min_px": args.min_px,
        "gauss_iters": args.gauss_iters, "width": width, "height": height, "focal_px": focal,
        "camera_distance": float(np.linalg.norm(centers - np.median(xyz, axis=0), axis=1).mean()),
        "check_rel_diff": check,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Risultati in", args.out)


if __name__ == "__main__":
    main()
