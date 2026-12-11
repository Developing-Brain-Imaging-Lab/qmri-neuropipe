# Third-party notices

qmri-neuropipe depends on third-party software distributed under its own
license terms. This notice is informational and does not replace the license
files shipped by those projects.

## dmipy-fit

- Project: https://github.com/dmrai-lab/dmipy-fit
- Package constraint: `dmipy-fit>=2.3,<2.4`
- License: `AGPL-3.0-only OR LicenseRef-Commercial`

The open-source integration in qmri-neuropipe uses dmipy-fit under
AGPL-3.0-only.

## dmipy-sim

- Project: https://github.com/dmrai-lab/dmipy-sim
- License: `AGPL-3.0-only OR LicenseRef-Commercial`

dmipy-fit 2.3 declares dmipy-sim as a runtime dependency. qmri-neuropipe's
Phase 1 integration uses the analytical fitting engine; direct Monte Carlo
simulation support is not yet exposed.

## NiiVue

- Project: https://github.com/niivue/niivue
- Version: 0.69.0 (`dist/niivue.umd.js`, vendored unmodified as
  `src/qmri_neuropipe/lib/assets/niivue.umd.js`)
- License: `BSD-2-Clause` (full text in
  `src/qmri_neuropipe/lib/assets/NIIVUE_LICENSE.txt`)

The Workbench viewer uses NiiVue as its GPU (WebGL2) slice and 3D canvas.

## Corresponding source

Source releases and container images must identify the exact qmri-neuropipe
release tag or Git commit from which they were built. The source repository is:

https://github.com/Developing-Brain-Imaging-Lab/qmri-neuropipe
