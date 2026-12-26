# FlyNet Connectome Data (`MaleCNS v1.0`)

`FlyNet` simulates the intact single-specimen adult male *Drosophila melanogaster* central nervous system (**Janelia `MaleCNS v1.0`**, Berg, Rubin, Plaza, Jefferis et al., 2025/2026: `164,587` traced neurons spanning both optic lobes, central brain, unbroken cervical neck axons, and complete thoracic/abdominal VNC).

## Automatic Download

Download the official public Janelia GCS feather tables directly into `data/malecns_v1/`:

```bash
python -m flynet.data.loader --download
```

Or via the installed CLI entrypoint:

```bash
flynet-setup --download --build-presets
```

You can also point `FlyNet` to any existing dataset directory by setting the `FLYNET_DATA_DIR` environment variable:

```bash
export FLYNET_DATA_DIR=/path/to/malecns_v1
```

## Official Public Janelia GCS Source Files

1. `body-annotations-male-cns-v1.0-minconf-0.5.feather`  
   `https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/body-annotations-male-cns-v1.0-minconf-0.5.feather`
2. `body-neurotransmitters-male-cns-v1.0.feather`  
   `https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/body-neurotransmitters-male-cns-v1.0.feather`
3. `connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather`  
   `https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather`

## Compiled Simulation Presets (`.npz` Cache)

On first load (or via `--build-presets`), `flynet.data.loader` compiles fast binary `.npz` tables and organ atlases directly from the raw EM connectome:

| Preset | Neurons | Description |
| :--- | ---: | :--- |
| `full_malecns` | `164,587` | Complete intact single-specimen EM connectome including `4,109` `R1-R8` photoreceptors, `89,384` native graded optic-lobe cells, central brain, unbroken neck axons, and complete VNC. |
| `fast_75k` | `~71,094` | Complete central brain, all `9,200` retinotopic `visual_projection` (VPN) neurons, all sensory roots, unbroken DNs/ANs, and entire VNC (strips internal `ol_intrinsic` / `R1-R8` for ~3x faster stepping). |
| `lite_6k` | `~6,200` | Real EM-extracted subcircuit preserving retinotopic `VPNs`, `OCG`, `JO`, all `53` `ORN` glomeruli, `VP1-5`, sweet/water/bitter `GRNs` + `SEZ -> PAM/PPL1`, stratified `KCs`, all `97` `MBONs`, all `340` `DANs`, `APL/DPM`, complete `EPG/Delta7/PEN/PFL` CX ring, functional `DNs`, all `387` 6-leg `MNs`, top VNC premotor INs, and 10-channel leg `SNs`. |
