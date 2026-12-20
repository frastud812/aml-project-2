# AML – Project 2: Pose-Agnostic Anomaly Detection with Gaussian Splatting

Progetto del corso di Advanced Machine Learning (Politecnico di Torino, a.a. 2026-27).
Riproduciamo **SplatPose** sul dataset **MAD-Sim** e lo estendiamo con difetti sintetici creati modificando lo splat
e con un detector addestrato su di essi.

Il codice di partenza è il repository ufficiale di SplatPose ([m-kruse98/SplatPose](https://github.com/m-kruse98/SplatPose)),
il cui README originale è in [README_SPLATPOSE.md](README_SPLATPOSE.md). La licenza del modulo Gaussian Splatting è in
[LICENSE.md](LICENSE.md) (uso non commerciale / ricerca).

## Team e responsabilità

### Parte 1 – Riproduzione di SplatPose e ablation

Lavoriamo tutti in parallelo sullo stesso task, **una classe di MAD-Sim a testa**. Ognuno, sulla propria classe:

1. riproduce SplatPose con le impostazioni di default (210 viste di training, 30k iterazioni di Gaussian Splatting,
   175 passi di raffinamento della posa) e confronta Image e Pixel AUROC con quelli del paper;
2. esegue le ablation: ogni impostazione viene cambiata da sola, con almeno 3 valori, tenendo le altre al default.

La tabella finale dell'ablation è la media sulle quattro classi, quindi **tutti usano gli stessi valori**.

| Persona | Classe | Branch | Notebook |
| --- | --- | --- | --- |
| Stefano Nuzzo | `02Unicorn` | `task1/02Unicorn` | `notebooks/task1_02Unicorn.ipynb` |
| Alessandro Demo | `03Mallard` | `task1/03Mallard` | `notebooks/task1_03Mallard.ipynb` |
| Francesco Fontana | `07Owl` | `task1/07Owl` | `notebooks/task1_07Owl.ipynb` |
| Marilena Delvecchio | `16Cat` | `task1/16Cat` | `notebooks/task1_16Cat.ipynb` |

| Ablation | Default | Valori provati | Nome della cartella in `runs/` |
| --- | --- | --- | --- |
| Viste di training | 210 | 42, 84, 126 | `abl_v<N>_it30k_k175` |
| Iterazioni di Gaussian Splatting | 30k | 3k, 7k, 15k | `abl_v210_it<N>k_k175` |
| Passi di raffinamento della posa | 175 | 50, 100, 300 | `abl_v210_it30k_k<N>` |

Le ablation si lanciano da `notebooks/task1_<CLASSE>_ablation.ipynb`, copia di `notebooks/task1_ablation_template.ipynb`
in cui si cambia la cella di configurazione. I risultati a 50 e 100 passi si ricavano dal run a 300, che salva le pose
intermedie.

### Parte 2 – Difetti sintetici

L'obiettivo è costruire le coppie (immagine con difetto, reference) con cui addestrare il detector della Parte 3. Il
difetto si crea modificando uno splat e si aggiunge a una foto sana che quello splat non ha mai visto: così le coppie
contengono gli stessi errori di ricostruzione e di posa che si trovano al test.

| Passo | Cosa si fa | Codice in `splat_editing/` | Notebook in `notebooks/` |
| --- | --- | --- | --- |
| 0 | Splat addestrato su 168 delle 210 viste di training (seed 0); le altre 42 restano escluse | `train_splat_subset.py` | `task2_splat_v168.ipynb` |
| 1 | Stima della posa e reference delle 42 viste escluse | `heldout_poses.py` | `task2_heldout_poses.ipynb` |
| 2 | Dimensione e visibilità delle gaussiane | `gaussian_stats.py` | `task2_gaussian_stats.ipynb` |
| 3 | Difetti (stain, missing, burr) e maschere | _da scrivere_ | _da scrivere_ |
| 4 | Coppie (immagine con difetto, reference) | _da scrivere_ | _da scrivere_ |

- Come nella Parte 1, ognuno lavora sulla propria classe; il codice è comune a tutte.
- Chi scrive il codice dei passi 3 e 4: _da decidere_.
- Le immagini di test di MAD-Sim servono **solo alla valutazione finale**: non si usano per creare i difetti né per
  sceglierne dimensioni, colori e posizioni.

### Parte 3 – Detector

_Suddivisione ancora da decidere._ Cartella prevista: `detector/` (detector single-stream e two-stream).

## Struttura del repository

```
.                     codice originale di SplatPose (train_and_render.py, pose_estimation.py, gaussian_splatting/, ...)
submodules/           rasterizer CUDA e simple-knn (submodule git)
notebooks/            notebook Colab per lanciare gli esperimenti
splat_editing/        Parte 2: splat a 168 viste, pose delle viste escluse, difetti sintetici e dataset
detector/             Parte 3: head single-stream e two-stream, training e valutazione
extensions/           estensione scelta
results/              SOLO le tabelle finali per il report (il metrics.csv "vivo" sta su Drive)
```

## Cosa va su GitHub e cosa su Drive

| GitHub (questo repo) | Google Drive (cartella `aml-project-2`) |
| --- | --- |
| Codice `.py`, notebook (con l'output delle celle) | Dataset MAD-Sim / MAD-Real (`.zip`) |
| Tabelle finali per il report (`results/`) | Splat addestrati (`.ply`), checkpoint (`.pth`), `metrics.csv` |
| README e documentazione | Pose stimate, reference, anomaly map, dataset sintetico |

Il dataset MAD non va mai pubblicato qui (repo pubblico + diritti del dataset). Il `.gitignore` blocca già i
formati pesanti più comuni, ma controllate sempre `git status` prima di un commit.

## Come lavoriamo su Google Drive

La cartella condivisa è `aml-project-2`. Ognuno la aggiunge al proprio Drive (*Condivisi con me* → clic destro →
*Organizza → Aggiungi scorciatoia → Il mio Drive*), così su Colab il percorso è uguale per tutti:
`/content/drive/MyDrive/aml-project-2`.

Principio: **ognuno scrive solo nella propria zona e legge da quelle degli altri; non si sovrascrive mai nulla**
(una nuova versione va in una nuova cartella).

| Cartella | Contenuto | Chi scrive | Chi legge |
| --- | --- | --- | --- |
| `data/` | `MAD-Sim.zip` e `MAD-Sim_3dgs.zip` (preparati con `prepare_lego_ad.py`), `model.zip` (retrieval per `PAD_utils`) | Una persona, una volta sola (sezione 5 del notebook di setup) | Tutti, a ogni sessione |
| `runs/` | Output di SplatPose (Parte 1): splat `.ply`, pose stimate, reference, anomaly map, metriche per classe | Ognuno nelle cartelle della propria classe | Tutti (Parte 3: pose e reference) |
| `synthetic/` | Parte 2: splat a 168 viste con pose e misure (`splat_v168/`); dataset sintetico: immagini con difetto, reference, maschere, pose, metadati | `splat_v168/`: ognuno nella cartella della propria classe. Dataset: _da decidere_ | Parti 2 e 3 |
| `heads/` | Checkpoint del detector (Parte 3) con la configurazione usata | _da decidere_ | Tutti |
| `results/` | `metrics.csv` (una riga per esperimento) e figure qualitative per il report | Tutti, solo aggiungendo righe | Tutti |
| `env/` | Estensioni CUDA già compilate (cache) | Il notebook di setup, in automatico | Il notebook di setup |

`data/` è **in sola lettura**: dopo il primo caricamento non si modifica più.

**Ogni sessione Colab parte da [`notebooks/00_session_setup.ipynb`](notebooks/00_session_setup.ipynb)**: monta Drive,
clona il proprio branch, compila le estensioni CUDA, copia i dati in locale e collega `runs/<EXP>/` su Drive.

### Nomi delle cartelle

Il nome dice con quali impostazioni è stato prodotto il contenuto:

```
runs/repro_v210_it30k_k175/02Unicorn/        riproduzione con impostazioni di default
runs/abl_v126_it30k_k175/02Unicorn/          ablation: 126 viste di training
synthetic/splat_v168/02Unicorn/              splat su 168 viste, con heldout_poses_k175/ e gaussian_stats/
synthetic/v1_stain-missing-burr/02Unicorn/   prima versione del dataset sintetico
heads/two-stream_syn-v1_effnet/              head two-stream addestrato su synthetic v1
```

- In ogni cartella di esperimento c'è un `info.json` con autore, data, impostazioni e **hash del commit git** usato.
- La cartella di riferimento della Parte 1 è `runs/repro_v210_it30k_k175/`: la Parte 3 usa le sue pose e i suoi
  reference per le immagini di test, quindi una volta completata una classe nessuno la modifica più. Per creare i
  difetti, la Parte 2 usa invece lo splat in `synthetic/splat_v168/`.
- Le estensioni usano lo stesso schema con prefisso `ext_` (es. `runs/ext_dinov2_.../`).

### Regole pratiche con Colab

1. **I dati si copiano, non si leggono da Drive**: a inizio sessione copiare gli zip da `data/` in `/content` e
   decomprimerli lì. Leggere migliaia di immagini direttamente da Drive è lentissimo.
2. **Salvare su Drive appena un passo finisce** (splat, pose, reference, metriche): se Colab si disconnette si perde
   solo il passo in corso.
3. **Tante immagini piccole → un `.zip` per classe** (dataset sintetico, reference): Drive le gestisce molto meglio.
4. **Il codice non sta su Drive**, sta su GitHub. Su Drive solo dati e risultati.
5. **Non cancellare il lavoro degli altri**: se qualcosa è sbagliato, scriverlo nel gruppo. Il cestino di Drive tiene i
   file 30 giorni.
6. **Un solo `metrics.csv`**: quello vivo è su Drive in `results/`. Alla fine si copiano in `results/` di questo repo
   solo le tabelle finali del report.

## Primo avvio

```bash
git clone --recursive https://github.com/<owner>/aml-project-2.git
cd aml-project-2
```

`--recursive` scarica anche i submodule CUDA. Se avete già clonato senza: `git submodule update --init --recursive`.

## Come lavoriamo con git

**Mai lavorare direttamente su `main`.** Ogni parte del progetto ha un proprio branch di integrazione; il lavoro di
ognuno sta in un branch che parte da lì.

### Branch della Parte 1

```
main
└── task1/base                 integrazione della Parte 1: codice comune + notebook di tutte le classi
    ├── task1/shared-fixes     correzioni e nuove opzioni al codice di SplatPose, che servono a tutti
    ├── task1/02Unicorn        notebook e run della classe 02Unicorn
    ├── task1/03Mallard        notebook e run della classe 03Mallard
    ├── task1/07Owl            notebook e run della classe 07Owl
    └── task1/16Cat            notebook e run della classe 16Cat
```

| Branch | Cosa contiene | Chi ci scrive |
| --- | --- | --- |
| `task1/base` | La versione condivisa della Parte 1. Si modifica solo con Pull Request | Nessuno direttamente |
| `task1/shared-fixes` | Modifiche ai file di SplatPose (`train_and_render.py`, `pose_estimation.py`, ...): correzioni di bug e opzioni per le ablation | Chiunque, con PR verso `task1/base` |
| `task1/<CLASSE>` | Solo il notebook della propria classe (`notebooks/task1_<CLASSE>.ipynb`) | Il responsabile della classe |

Regole:

1. **Il codice di SplatPose si cambia solo su `task1/shared-fixes`**, mai sul branch della propria classe: la
   modifica deve arrivare a tutti, e le quattro classi devono girare con lo stesso codice, altrimenti i risultati
   non sono confrontabili.
2. **Per ricevere le modifiche condivise** (una PR di `task1/shared-fixes` appena accettata), dal branch della
   propria classe:
   ```bash
   git switch task1/<CLASSE>
   git pull
   git merge origin/task1/base
   git push
   ```
   Prima di lanciare un run, controllate di avere l'ultima versione di `task1/base`.
3. **Ogni notebook è un file separato** (`task1_<CLASSE>.ipynb`): così i branch delle classi non toccano mai gli
   stessi file e i merge non hanno conflitti.
4. **Quando una classe è completa** (riproduzione e ablation), si apre una PR da `task1/<CLASSE>` verso `task1/base`.
5. **A fine Parte 1** si apre una PR da `task1/base` verso `main`.

### Branch della Parte 2

```
main
└── task2/base                    integrazione della Parte 2: codice comune + notebook di tutte le classi
    ├── task2/splat-v168-shared   codice comune dei passi 0, 1 e 2
    ├── task2/02Unicorn           notebook con i risultati della classe 02Unicorn
    ├── task2/03Mallard           notebook con i risultati della classe 03Mallard
    ├── task2/07Owl               notebook con i risultati della classe 07Owl
    └── task2/16Cat               notebook con i risultati della classe 16Cat
```

Valgono le stesse regole della Parte 1: il codice comune si cambia solo su un branch condiviso, con PR verso
`task2/base`; il branch di una classe contiene solo i suoi notebook e si unisce a `task2/base` quando la classe è
completa. Fino al merge di `task2/base` in `main`, codice e notebook della Parte 2 si trovano solo nei branch `task2/`.

### Notebook e interfacce condivise

**Notebook:** è meglio committarli **con l'output delle celle**, così risultati, tabelle e figure si vedono
direttamente su GitHub senza rieseguire nulla. Attenzione però: gli output cambiano a ogni esecuzione, quindi se due
persone modificano lo stesso notebook su branch diversi il merge darà quasi sicuramente conflitti, difficili da
risolvere a mano. Per questo ognuno modifica solo il notebook della propria classe.

**Da Colab:** il modo più semplice è modificare il codice in locale e usare Colab solo per eseguire
(`git clone` / `git pull` del branch). Per salvare un notebook direttamente da Colab:
*File → Salva una copia in GitHub*, scegliendo il proprio branch (mai `main`).

**Interfacce condivise** (formato pose, reference, maschere, funzione di valutazione): ogni modifica passa da una
PR rivista da chi ne dipende.
