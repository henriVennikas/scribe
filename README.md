# Scribe

Generate paired Blender renders of scribed, coated carbon steel plates and calculate the mean corrosion extent from the original steel opening. Each specimen has a known geometry, a scalar reference in millimetres and 17 feature maps. The same cut and plate appear in both views, with small differences in placement under the simulated scanner.

![Scribed plate before corrosion, the same plate after corrosion, and the same corrosion geometry on white paint](docs/examples/346163-plates.png)

**Seed `346163` · Mean corrosion extent 4.587 mm.** The first two renders use a charcoal topcoat to make the scribe and corrosion easier to see. The right-hand render shows the original white coating from the published plan. Both after views share the same corrosion geometry.

The ten [generation plans](plans) reproduce the specimens in [Synthetic Image Dataset for Measuring Corrosion Around Scribes on Coated Carbon Steel](https://doi.org/10.5281/zenodo.25398336). The Zenodo release provides the original 20,000 RGB images and scalar references. Use this repository to inspect the geometry, generate additional labels or change the experiment.

## Reproduce one plate

Use Python 3.12 and run the commands from the repository root. The commands below use a POSIX shell. On Windows, activate the environment using `.venv\Scripts\Activate.ps1` in PowerShell.

```sh
git clone https://github.com/henriVennikas/scribe.git
cd scribe
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scribe --seed 342742 --geometry-only --output geometry
```

Open [the first plan](plans/plan_01.csv) to see the inputs. The command creates `geometry/342742/geometry.json`, `reference.json` and a completion record. It requires no Blender installation. The expected result is **0.060 mm**.

### Render the pair

Install Blender separately. The reference environment uses Blender 5.1.2 with Cycles. Put the executable on your PATH, set the `BLENDER` environment variable or pass `--blender`.

```sh
python -m scribe --seed 342742 --output output
```

To render the white plate shown at the top of this page, run `python -m scribe --seed 346163 --output output`.

The default device is the CPU. The published renders used Apple Metal. To select Metal on macOS, run

```sh
python -m scribe --seed 342742 --output metal --device METAL \
  --blender /Applications/Blender.app/Contents/MacOS/Blender
```

The renderer uses an orthographic field height of 164 mm, a resolution of 1,440 × 2,160 pixels and 16 samples per pixel. The projected pitch is 164/2,160 mm per pixel on both axes. Both views use independent scanner poses, so register them before direct pixel comparisons.

### Generate a batch or change the inputs

```sh
python -m scribe --batch 1 --limit 3 --output output --resume
python -m scribe --batch 1 --output output --resume
```

The second command processes the rest of batch 1. Each batch has 1,000 specimens with 800 training, 100 validation and 100 test rows. Full output includes two packed scenes per specimen. Budget roughly 60 GB per batch, with additional space for intermediate files. Use `--geometry-only` for a smaller run.

Each completed specimen occupies a separate directory named by seed. The generator stops on a failed check. Existing directories are protected. With `--resume`, it skips an existing specimen only when the plan row, mode and saved file hashes match. Use a fresh output directory after changing the generator or its environment.

For a new design, create a CSV with the exact header below and run `python -m scribe --plan custom.csv --output custom`.

```csv
seed,split,bracket,mean_um,family,colour,target_R,target_G,target_B
900001,train,3,1350,broad,custom,92,118,152
```

| Input | Meaning |
|---|---|
| `seed` | Unique integer from 0 to 1,073,741,823. Keep both views together when splitting data. |
| `split`, `bracket` | Experimental labels. The published design uses ten 0.5 mm groups. |
| `mean_um` | Target mean lateral extent in integer micrometres, from 0 to 5,000. |
| `family`, `colour` | Use `anchor` with White, Black, Blue, Grey, Green or Brown, or `broad` with a descriptive label. |
| `target_R`, `target_G`, `target_B` | Scanner colour targets, each from 0 to 255. The response calibration maps them to shader inputs. |

A seed controls the stochastic draws. Reuse the complete plan row to reproduce a published specimen. For controlled variations, retain the seed and change one parameter in a separate plan and output directory. Changing the mean extent also affects the distribution of edge corrosion and runoff. The [wear model](scribe/wear.py) defines this dependence.

## Reference calculation

For a straight scribe, the implementation follows the area method in ISO 4628-8:2012, Section 6.2, Equation (7). For this model, the original opening is defined at the exposed steel surface. Primer can remain visible inside a wider topcoat opening. Only the interval between the actual scribe endpoints contributes to the reference, even if the rendered corrosion extends beyond them.

```text
mean lateral extent = (footprint area − original steel opening area) / (2 × scribe length)

seed 342742         = (113.61783 mm² − 100.23783 mm²) / (2 × 111.5 mm)
                    = 0.060 mm
```

![Close-up of the scribe before and after corrosion, with the original steel opening in navy, measured lateral spread in blue and excluded ends in orange](docs/examples/346163-measurement.png)

For seed `346163`, the blue region covers 1,012.8096 mm² between the endpoints of the 110.4 mm scribe. Dividing by twice that length gives **4.587 mm**. The orange tips lie outside the evaluation interval.

<details>
<summary>How the corrosion width varies along this scribe</summary>

![Local corrosion extent on the left and right sides narrows near the middle and widens towards both ends. The dashed line marks the 4.587 mm mean.](docs/examples/346163-width-field.png)

Each colour strip shows the distance from one original steel edge to the corrosion front at each position. The curves below show the same distances in millimetres. The dashed line is the mean over both sides and the full evaluated length.

</details>

The generator samples the two edges at 20 µm intervals and joins successive integer coordinates with straight segments. Shared broad variations and separate fine perturbations determine the shape. The area calculation uses the integer shoelace sum and checks it against the integral of the two piecewise-linear edge advances. Both must recover the target. A zero value permits oxidation within the original steel opening.

After rendering, the generator reopens each packed scene and verifies the mesh geometry. It checks the recovered mean against the reference within 0.000001 mm and the projected coverage mean within 0.00001 mm. These thresholds check numerical consistency in the simulation. They do not quantify uncertainty for measurements on physical plates. The prescribed widths describe an experimental population, without a time-to-corrosion model.

## Output files

| Files within each seed directory | Contents |
|---|---|
| `geometry.json`, `reference.json` | Integer contours in µm, plate and scanner transforms, evaluated areas in mm², length and `reference_mm` in mm |
| `before.png`, `after.png` | Blender renders. Read the RGB channels for comparison with Zenodo. |
| `before.blend`, `after.blend` | Packed steel, primer and topcoat scenes with scanner lighting |
| `features/index.json`, `features/*.png` | 17 maps, frame assignments, units and projection results |
| `checks.json`, `render_device.json` | Mesh verification, texture digests and rendering backend |
| `wear.json`, `runoff.json`, `parameters.json`, other PNGs | Surface parameters and intermediate material fields |
| `complete.json` | Input row, execution mode and SHA-256 digests of the generated files |

Read the feature PNGs as unsigned 16-bit values and divide by 65,535. Only the maps marked `area_fraction` measure pixel coverage. In particular, summing `lateral_corrosion.png` after normalisation and multiplying by the squared pixel pitch gives the net evaluated corrosion area. The other maps describe source strengths or RGB mixing weights.

## Verification

```sh
python -m unittest discover -s tests -v
python -m scribe.verify --batch 1
python -m scribe.verify
```

The first command runs short tests. The last two rebuild geometry in memory for one batch or all 10,000 specimens and compare its SHA-256 digest with the archived geometry JSON. Run with Python assertions enabled. Exact hashes include floating-point metadata and the serialised plan row, so use the pinned dependencies and Python 3.12 for comparisons. The original host used Python 3.12.16 on Apple silicon.

All 10,000 geometries matched the archived JSON byte for byte during extraction of this generator. Cycles output may vary slightly across runs, hardware and Blender versions. For pixel-level benchmarking, use the [archived RGB renders](https://doi.org/10.5281/zenodo.25398336).

## Source guide

- [Geometry](scribe/geometry.py) and [plate placement](scribe/plate.py) define the specimen, stochastic fronts, clipping and measurement.
- [Surface fields](scribe/surface.py), [runoff](scribe/runoff.py) and [textures](scribe/textures.py) generate the material inputs.
- [Rendering](scribe/render.py), [materials](scribe/materials.py) and [paint](scribe/paint.py) build the three physical layers and apply the composite noise field.
- [Coordinate frames](scribe/frames.py) and [feature maps](scribe/maps.py) project the geometry into each view.
- [Assets](assets) include the scanner scene, 16-bit composite paint field and calibration constants.

## Dataset citation

Henri Vennikas (2026). *Synthetic Image Dataset for Measuring Corrosion Around Scribes on Coated Carbon Steel*. Zenodo. [10.5281/zenodo.25398336](https://doi.org/10.5281/zenodo.25398336).

When reporting regenerated data, record the Git commit, plan, Python dependencies, Blender version and rendering device.

This work is co-funded by the European Union via the Estonian Research Council SekMo project “Smart Measurement Methods for Estimating Quality of Metal Surface Coatings.”
