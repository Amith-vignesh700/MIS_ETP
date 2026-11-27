# Ultrasound elastography from paired RF frames

Two ultrasound echoes taken before and after compression contain a small shift. This team project follows that shift into a displacement field, then estimates axial strain from how the displacement changes with depth. RF is the radio-frequency signal captured before conversion to a conventional ultrasound image.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/readme-media/workflow.png">
  <img src="docs/readme-media/workflow.gif" width="100%" alt="A synthetic radio-frequency trace after compression is shifted four samples relative to the original echo.">
</picture>

Synthetic echoes illustrate a four-sample delay along one ultrasound beam. [View the still figure](docs/readme-media/workflow.png)

## Follow the signal

1. **Prepare the pair.** The preprocessing notebook reads MATLAB RF data and explores frequency filtering and dynamic mode decomposition.
2. **Estimate motion.** A CNN–LSTM model is pretrained on simulation data, then adapted with an alignment objective and regularization on unlabeled RF pairs.
3. **Inspect strain.** Axial displacement describes motion along the beam. Two neighboring depths moving equally can translate together with little axial strain. Different displacements at those depths produce a strain estimate.
4. **Compare methods.** The last notebook is organized around contrast-to-noise ratio and a paired statistical comparison. When reading a result, check which RF pairs, model weights and comparison method produced it. [Notebooks](notebooks)

The web interface is a way to inspect an experiment. The repository lists numerical validation targets, with the achieved column unfilled. Its grade labels have no published pathology-validated accuracy here. [Project guide](COMPLETE_BEGINNER_GUIDE.md)

## Start the local interface

Clone the team repository and enter the project root.

~~~powershell
git clone https://github.com/Amith-vignesh700/MIS_ETP.git
Set-Location MIS_ETP
~~~

Create the project-root `.env` described in the guide with a fresh Django `SECRET_KEY` and local `ALLOWED_HOSTS`. For trained inference, prepare the checkpoint from notebook 03 and make it available at the backend's configured weights path. Compose mounts a named volume there. With Docker Desktop running, start the services.

~~~powershell
docker compose config --quiet
docker compose up --build -d
curl.exe http://localhost/api/health/
~~~

Open **http://localhost/**. Nginx serves the interface and forwards API requests to Django. A successful health check confirms the service responds. Check the model-loading status before interpreting an inference result. End the local session with `docker compose down`. [Compose configuration](docker-compose.yml) · [Backend](backend) · [Frontend](frontend)

## Data and team context

The research workflow uses ultrasound simulations and phantom or in-vivo RF data published by Concordia's IMPACT group. Data access and attribution are separate from the team implementation. [Simulation database](https://users.encs.concordia.ca/~impact/ultrasound-elastography-simulation-database/) · [RF dataset](https://users.encs.concordia.ca/~impact/ultrasound-elastography-dataset-for-unsupervised-training/)

This is the collaborative Phase 1 repository under Amith Vignesh's account. Phase 2 asks when an estimated strain measurement is reliable enough to keep. [ElastoRisk](https://github.com/Bhargav12-surya/elastorisk-mis-phase-2-)
