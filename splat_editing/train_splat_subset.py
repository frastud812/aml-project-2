# Parte 2, passo 0: splat addestrato su un sottoinsieme delle viste di training.
#
# Le viste escluse sono immagini di training sane, con posa nota, che questo splat non ha mai visto: rispetto allo
# splat sono nella stessa situazione delle immagini di test. Servono a costruire coppie (immagine, reference) che
# contengono gli stessi errori di ricostruzione e di posa che il detector incontrera' al test.
#
# Il training del 3DGS e' identico a quello della riproduzione (train_and_render.py): cambiano solo le viste usate.
#
# Uso (dalla cartella del repo):
#   python splat_editing/train_splat_subset.py -c <class> -views 168 -out <cartella di uscita>
#
# Nella cartella di uscita:
#   split.json          quali viste sono nel training e quali escluse (per queste anche la posa vera)
#   point_cloud/iteration_<N>/point_cloud.ply, cfg_args, cameras.json, input.ply   scritti dal 3DGS
import os
import sys
import json
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)   # per importare view_subsets e gaussian_splatting anche lanciando lo script da qui

from view_subsets import choose_train_views, make_3dgs_subset


def splat_path(out_dir, gauss_iters):
    return os.path.join(out_dir, "point_cloud", f"iteration_{gauss_iters}", "point_cloud.ply")


def make_split(class_dir, n_views, seed):
    """Divide le viste di transforms_train.json in viste di training e viste escluse.
    Usa choose_train_views, come make_3dgs_subset: le viste di training sono le stesse dello splat addestrato."""
    with open(os.path.join(class_dir, "transforms_train.json")) as f:
        transforms = json.load(f)
    frames = transforms["frames"]
    n_total = len(frames)
    train_idx = [int(i) for i in choose_train_views(n_total, n_views, seed)]
    heldout_idx = [i for i in range(n_total) if i not in set(train_idx)]
    return {
        "n_total": n_total,
        "n_train": len(train_idx),
        "n_heldout": len(heldout_idx),
        "seed": seed,
        "camera_angle_x": transforms["camera_angle_x"],
        # index = posizione in transforms_train.json (e tra le immagini di training ordinate per numero)
        "train": [{"index": i, "file_path": frames[i]["file_path"]} for i in train_idx],
        "heldout": [{"index": i, "file_path": frames[i]["file_path"],
                     "transform_matrix": frames[i]["transform_matrix"]} for i in heldout_idx],
    }


def train_3dgs(data_dir, out_dir, gauss_iters, seed):
    # Stessi argomenti del training in train_and_render.py: sfondo bianco (-w), --eval, colore senza dipendenza
    # dalla vista (--sh_degree 0). Gli import sono qui perche' richiedono la GPU e le estensioni CUDA.
    import torch
    from gaussian_splatting.train import (ArgumentParser, ModelParams, OptimizationParams, PipelineParams,
                                          safe_state, training)

    training_args = ["-w", "--eval", "-s", data_dir, "-m", out_dir, "--iterations", str(gauss_iters),
                     "--sh_degree", "0"]
    print("training args:", training_args)
    parser = ArgumentParser(description="3DGS Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, gauss_iters])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[gauss_iters])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    args = parser.parse_args(training_args)
    args.save_iterations.append(args.iterations)

    safe_state(args.quiet, seed)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations,
             args.checkpoint_iterations, args.start_checkpoint, args.debug_from)


def main():
    parser = argparse.ArgumentParser(description="Splat addestrato su un sottoinsieme delle viste di training")
    parser.add_argument("-c", "-classname", required=True, help="classe di MAD-Sim, es. 07Owl")
    parser.add_argument("-views", type=int, default=168, help="viste di training usate dallo splat")
    parser.add_argument("-seed", type=int, default=0, help="seed della scelta delle viste e del training")
    parser.add_argument("-gauss_iters", type=int, default=30000, help="iterazioni del 3DGS")
    parser.add_argument("-data_path", default="MAD-Sim_3dgs/", help="cartella con i dati nel formato del 3DGS")
    parser.add_argument("-out", required=True, help="cartella in cui salvare lo splat")
    args = parser.parse_args()

    out_dir = args.out
    splat = splat_path(out_dir, args.gauss_iters)
    if os.path.exists(splat):
        print("Splat gia' addestrato:", splat)
        return

    os.makedirs(out_dir, exist_ok=True)
    class_dir = os.path.join(args.data_path, args.c)

    # 1. Lo split, salvato prima del training: le viste escluse servono anche se il training si interrompe
    split = make_split(class_dir, args.views, args.seed)
    assert split["n_heldout"] > 0, f"Con {args.views} viste su {split['n_total']} non resta nessuna vista esclusa"
    with open(os.path.join(out_dir, "split.json"), "w") as f:
        json.dump(split, f, indent=2)
    print(f"Viste di training: {split['n_train']}, escluse: {split['n_heldout']} (seed {args.seed})")

    # 2. La cartella con solo le viste di training; controllo che siano esattamente quelle dello split
    data_dir = make_3dgs_subset(class_dir, args.views, args.seed)
    with open(os.path.join(data_dir, "transforms_train.json")) as f:
        used = [fr["file_path"] for fr in json.load(f)["frames"]]
    assert used == [t["file_path"] for t in split["train"]], "Le viste del sottoinsieme non coincidono con lo split"

    # 3. Il training del 3DGS
    train_3dgs(data_dir, out_dir, args.gauss_iters, args.seed) 
    assert os.path.exists(splat), f"Il training non ha salvato lo splat: {splat}"


if __name__ == "__main__":
    main()
