# rbp-pipeline with every external tool it uses: bedtools, samtools, MEME Suite (STREME, Tomtom),
# Node.js + docx (Word report). CPU-only PyTorch.
#   docker build -t rbp-pipeline .
#   docker run --rm -v "$PWD":/data -w /data rbp-pipeline rbp-pipeline run my_protein.yaml
FROM mambaorg/micromamba:2.0.5

COPY --chown=$MAMBA_USER:$MAMBA_USER docker/environment.yml /tmp/environment.yml
RUN micromamba install -y -n base -f /tmp/environment.yml && micromamba clean --all --yes

# Use the environment without activation scripts, so `docker run image cmd` and Nextflow both find it,
# whichever user id the container runs as.
#
# The Nextflow docker profile runs the container as the host user (`-u $(id -u):$(id -g)`) so output
# files are not owned by root. That uid is not in the image's /etc/passwd, so anything that looks the
# user up by uid fails: `getpass.getuser()` falls back to `pwd.getpwuid(os.getuid())` and raises
# `KeyError: getpwuid(): uid not found`. PyTorch hits this when it builds its inductor cache path.
# USER gives every such lookup an answer without a passwd entry (getpass checks the environment
# first), and TORCHINDUCTOR_CACHE_DIR keeps PyTorch off that path altogether and in a writable place.
ENV PATH=/opt/conda/bin:$PATH \
    HOME=/tmp \
    USER=rbp \
    MPLCONFIGDIR=/tmp/matplotlib \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    RBP_PIPELINE_NODE_DIR=/opt/rbp-node \
    PYTHONDONTWRITEBYTECODE=1

USER root
RUN mkdir -p /opt/rbp-node && npm install --prefix /opt/rbp-node docx && chmod -R a+rX /opt/rbp-node

COPY . /opt/rbp-pipeline
RUN pip install --no-cache-dir --no-deps /opt/rbp-pipeline \
    && rbp-pipeline --version && bedtools --version && samtools --version | head -1 && streme --version

USER $MAMBA_USER
WORKDIR /data
ENTRYPOINT []
CMD ["rbp-pipeline", "--help"]
