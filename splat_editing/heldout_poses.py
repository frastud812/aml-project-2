# Parte 2, passo 1: stima della posa sulle viste di training escluse dallo splat.
#
# Per ogni vista esclusa (split.json, passo 0) si fa quello che SplatPose fa su un'immagine di test: posa grossolana
# con LoFTR tra le viste di training dello splat, poi raffinamento con k passi di discesa del gradiente. Il codice
# e' quello di pose_estimation.py. A differenza del test, la posa vera e' nota, quindi si possono misurare:
#   - l'errore della posa grossolana e di quella raffinata (rotazione in gradi, distanza tra i centri delle camere);
#   - il PSNR tra foto, render alla posa vera e render alla posa stimata, che separa l'errore di ricostruzione
#     dello splat (foto <-> render alla posa vera) da quello di posa (render alla posa vera <-> render alla stimata).
#
# Uso (dalla cartella del repo):
#   python splat_editing/heldout_poses.py -c 07Owl -splat_dir <cartella dello splat> -out <cartella di uscita>
#
# Nella cartella di uscita, per ogni vista (es. train_007):
#   train_007_ref.png   render alla posa stimata: il reference che SplatPose userebbe al test
#   train_007_gt.png    render alla posa vera
#   train_007.json      pose, errori, PSNR e tempo
# e alla fine heldout_poses.csv con una riga per vista.
import os
import sys
import csv
import json
import argparse

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


# ---------------------------------------------------------------------------------------------------------------
# Convenzioni delle pose
#   - Blender (transforms.json): matrice camera -> mondo (c2w), con gli assi y e z della camera opposti a quelli
#     del 3DGS.
#   - 3DGS: matrice mondo -> camera (w2c). La Camera del renderer riceve R = w2c[:3, :3].T e T = w2c[:3, 3].
#   - Raffinamento di SplatPose: la camera resta ferma alla posa grossolana e si spostano le gaussiane,
#     x' = R_t^T x + T_t (DiffGaussianModel: xyz @ R + T). La camera equivalente e' quindi w2c_init @ [R_t^T | T_t].
# ---------------------------------------------------------------------------------------------------------------

def blender_to_w2c(c2w_blender):
    # stesse operazioni di readCamerasFromTransforms (dataset_readers.py) e di pose_estimation.py
    c2w = np.array(c2w_blender, dtype=np.float64)
    c2w[:3, 1:3] *= -1
    return np.linalg.inv(c2w)


def refined_w2c(w2c_init, R_t, T_t):
    # camera equivalente alla camera iniziale con le gaussiane spostate da (R_t, T_t)
    move = np.eye(4)
    move[:3, :3] = np.asarray(R_t, dtype=np.float64).T
    move[:3, 3] = np.asarray(T_t, dtype=np.float64)
    return w2c_init @ move


def rotation_error_deg(w2c_a, w2c_b):
    # angolo della rotazione che porta l'orientamento di una camera sull'altra
    R = w2c_a[:3, :3] @ w2c_b[:3, :3].T
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def camera_center(w2c):
    return -w2c[:3, :3].T @ w2c[:3, 3]


def center_distance(w2c_a, w2c_b):
    # distanza tra le posizioni delle due camere, nelle unita' della scena
    return float(np.linalg.norm(camera_center(w2c_a) - camera_center(w2c_b)))


def psnr(a, b, object_only=False):
    # a, b: array float in [0, 1], 3 x H x W. Con object_only si escludono i pixel di sfondo (bianchi in entrambe)
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if object_only:
        mask = ((a < 0.99) | (b < 0.99)).any(axis=0)
        a, b = a[:, mask], b[:, mask]
    mse = float(np.mean((a - b) ** 2))
    return float('inf') if mse == 0 else float(-10 * np.log10(mse))


def paper_errors(c2w_gt, c2w_coarse, R_t, T_t):
    """Errori calcolati come in evaluate_pose_estimation (pose_estimation.py).
    Sono messi a confronto con i valori riportati dal paper nella Tabella 4."""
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


def view_number(file_path):
    # './train/train_007' (MAD-Sim_3dgs) oppure './train/good/7.png' (MAD-Sim) -> 7
    name = os.path.basename(file_path).split(".")[0]
    return int(name.split("_")[-1])


CSV_FIELDS = ["view", "index", "coarse_view", "coarse_rot_deg", "coarse_center_dist", "rot_deg", "center_dist",
              "psnr_photo_gt", "psnr_photo_ref", "psnr_gt_ref", "psnr_obj_photo_gt", "psnr_obj_photo_ref",
              "psnr_obj_gt_ref", "paper_coarse_trans", "paper_coarse_rot", "paper_trans", "paper_rot_phi1",
              "paper_rot_phi2", "check_max_diff", "time_ms"]


def write_csv(out_dir, names):
    rows = []
    for name in names:
        with open(os.path.join(out_dir, name + ".json")) as f:
            rows.append(json.load(f))
    with open(os.path.join(out_dir, "heldout_poses.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Stima della posa sulle viste di training escluse dallo splat")
    parser.add_argument("-c", "-classname", required=True, help="classe di MAD-Sim, es. 07Owl")
    parser.add_argument("-splat_dir", required=True, help="cartella dello splat del passo 0 (con split.json)")
    parser.add_argument("-out", required=True, help="cartella in cui salvare i risultati")
    parser.add_argument("-k", type=int, default=175, help="passi di raffinamento della posa")
    parser.add_argument("-gauss_iters", type=int, default=30000, help="iterazioni dello splat da caricare")
    parser.add_argument("-data_dir", default="MAD-Sim/", help="cartella di MAD-Sim")
    args = parser.parse_args()

    import torch
    from PIL import Image
    from gaussian_splatting.arguments import ModelParams, PipelineParams, get_combined_args
    from gaussian_splatting.gaussian_renderer import render
    from gaussian_splatting.scene import GaussianModel, DiffGaussianModel
    from gaussian_splatting.scene.cameras import Camera
    from gaussian_splatting.utils.loss_utils import l1_loss, ssim
    from utils_pose_est import DefectDataset, pose_retrieval_loftr, camera_transf
    from pose_estimation import rendering_to_uint8

    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    splat_path = os.path.join(args.splat_dir, "point_cloud", f"iteration_{args.gauss_iters}", "point_cloud.ply")
    assert os.path.exists(splat_path), f"Splat non trovato: {splat_path}"
    with open(os.path.join(args.splat_dir, "split.json")) as f:
        split = json.load(f)

    # --- Immagini e pose di training di MAD-Sim, caricate come in main_pose_estimation ---
    trainset = DefectDataset(args.data_dir, args.c, "train", True, True)
    image_index = {view_number(p): i for i, p in enumerate(trainset.images)}
    poses = {view_number(fr["file_path"]): np.array(fr["transform_matrix"])
             for fr in trainset.camera_transforms["frames"]}
    fov = trainset.camera_angle

    # LoFTR cerca la posa grossolana solo tra le viste usate per addestrare lo splat
    train_views = [view_number(t["file_path"]) for t in split["train"]]
    gallery = torch.cat([trainset[image_index[v]][0][None] for v in train_views], dim=0)
    gallery = torch.movedim(torch.nn.functional.interpolate(gallery, (400, 400)), 1, 3).numpy()
    gallery_poses = np.stack([poses[v] for v in train_views])
    print(f"LoFTR usa {len(train_views)} viste di training; viste escluse da elaborare: {split['n_heldout']}")

    # --- Impostazioni del renderer, lette da cfg_args dello splat ---
    model_parser = argparse.ArgumentParser(description="Testing script parameters")
    model = ModelParams(model_parser, sentinel=True)
    pipeline = PipelineParams(model_parser)
    model_args = get_combined_args(model_parser, my_cmdline=["-w", "--eval", "-m", args.splat_dir])
    dataset = model.extract(model_args)
    pipeline = pipeline.extract(model_args)
    background = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")

    splat = GaussianModel(dataset.sh_degree)   # splat fermo, per i render alle pose vere e stimate
    splat.load_ply(splat_path)

    def camera(w2c, image):
        return Camera(colmap_id=0, R=w2c[:3, :3].T, T=w2c[:3, 3], FoVx=fov, FoVy=fov, image=image,
                      gt_alpha_mask=None, image_name="view", uid=0)

    def render_at(w2c, image):
        with torch.no_grad():
            return render(camera(w2c, image), splat, pipeline, background)["render"].clamp(0, 1)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    names = []
    for entry in split["heldout"]:
        view = view_number(entry["file_path"])
        name = os.path.basename(entry["file_path"])
        names.append(name)
        out_json = os.path.join(args.out, name + ".json")
        if os.path.exists(out_json):
            print(f"{name}: gia' elaborata")
            continue

        photo = trainset[image_index[view]][0]          # 3 x 800 x 800 in [0, 1], come le immagini di test
        c2w_gt = np.array(entry["transform_matrix"])
        assert np.allclose(c2w_gt, poses[view]), f"{name}: la posa di split.json non coincide con quella di MAD-Sim"

        # 1. Posa grossolana: la vista di training piu' simile secondo LoFTR (codice di main_pose_estimation)
        obs_img = torch.movedim(torch.nn.functional.interpolate(photo[None], (400, 400)).squeeze(), 0, 2)
        c2w_coarse = pose_retrieval_loftr(gallery * 255, obs_img.numpy() * 255, gallery_poses)
        coarse_view = train_views[int(np.where((gallery_poses == c2w_coarse).all(axis=(1, 2)))[0][0])]
        w2c_coarse = blender_to_w2c(c2w_coarse)
        init = np.eye(4)
        init[:3, :3] = w2c_coarse[:3, :3].T      # R e T della Camera, salvati nello stesso formato di c2w_init
        init[:3, 3] = w2c_coarse[:3, 3]          # in pose_cache_k*/ (pose_estimation.py)

        # 2. Raffinamento: stesso ciclo di main_pose_estimation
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

        # 3. Posa stimata come camera, render alla posa vera e alla posa stimata
        R_t = gaussians.R.detach().cpu().numpy()
        T_t = gaussians.T.detach().cpu().numpy()
        w2c_est = refined_w2c(w2c_coarse, R_t, T_t)
        w2c_gt = blender_to_w2c(c2w_gt)
        ref = rendering.detach().clamp(0, 1)                  # il reference, come in main_pose_estimation
        render_est = render_at(w2c_est, photo)
        render_gt = render_at(w2c_gt, photo)
        # Controllo delle conversioni: il render dello splat fermo alla posa stimata deve coincidere con il
        # reference ottenuto spostando le gaussiane. Se non coincide, la posa stimata e' calcolata male.
        check = float((render_est - ref).abs().max())

        P, G, F = photo.numpy(), render_gt.cpu().numpy(), ref.cpu().numpy()
        result = {
            "view": name, "index": entry["index"], "coarse_view": f"train_{coarse_view:03d}",
            "coarse_rot_deg": rotation_error_deg(w2c_coarse, w2c_gt),
            "coarse_center_dist": center_distance(w2c_coarse, w2c_gt),
            "rot_deg": rotation_error_deg(w2c_est, w2c_gt),
            "center_dist": center_distance(w2c_est, w2c_gt),
            "psnr_photo_gt": psnr(P, G), "psnr_photo_ref": psnr(P, F), "psnr_gt_ref": psnr(G, F),
            "psnr_obj_photo_gt": psnr(P, G, True), "psnr_obj_photo_ref": psnr(P, F, True),
            "psnr_obj_gt_ref": psnr(G, F, True),
            **paper_errors(c2w_gt, c2w_coarse, R_t, T_t),
            "check_max_diff": check,
            "time_ms": start.elapsed_time(end),
            # pose: c2w di Blender (vera e grossolana), w2c del 3DGS (vera e stimata), e la trasformazione stimata
            "c2w_gt": c2w_gt.tolist(), "c2w_coarse": np.asarray(c2w_coarse).tolist(),
            "w2c_gt": w2c_gt.tolist(), "w2c_est": w2c_est.tolist(),
            "c2w_init": init.tolist(), "R": R_t.tolist(), "T": T_t.tolist(),
        }

        # 4. Salvataggio: prima le immagini, per ultimo il .json
        Image.fromarray(rendering_to_uint8(ref).permute(1, 2, 0).numpy()).save(os.path.join(args.out, name + "_ref.png"))
        Image.fromarray(rendering_to_uint8(render_gt).permute(1, 2, 0).numpy()).save(os.path.join(args.out, name + "_gt.png"))
        with open(out_json, "w") as f:
            json.dump(result, f, indent=2)
        warn = "  ATTENZIONE: controllo delle conversioni fallito" if check > 0.05 else ""
        print(f"{name}: LoFTR -> {result['coarse_view']} ({result['coarse_rot_deg']:.1f} gradi), "
              f"dopo {args.k} passi {result['rot_deg']:.2f} gradi, PSNR foto-reference {result['psnr_photo_ref']:.1f} dB{warn}")

    write_csv(args.out, names)
    print("Risultati in", os.path.join(args.out, "heldout_poses.csv"))


if __name__ == "__main__":
    main()
