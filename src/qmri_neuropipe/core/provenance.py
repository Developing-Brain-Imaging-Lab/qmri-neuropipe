"""
Provenance tracking for qMRI neuroimaging pipelines.

This module provides comprehensive tracking of:
- Processing steps and parameters
- Input and output files
- Software versions and dependencies
- Computational environment
- Execution timing
- Data provenance (file hashes)

Classes:
    ProvenanceTracker: Main class for tracking provenance
"""

from pathlib import Path
from typing import Dict, Any, Optional
import json
import hashlib
import os
import platform
import sys
from datetime import datetime
import subprocess
import logging
import tempfile


logger = logging.getLogger(__name__)

CHECKSUM_ALGORITHM = "sha256"
_CHUNK_BYTES = 1024 * 1024

# Set by container_runner on the host and passed into the container with
# ``--env``; the SIF itself is usually not readable from inside the container.
CONTAINER_IMAGE_ENV = "QMRI_CONTAINER_IMAGE"
# Set by the parallel runner: attempt number, limits and earlier failures.
SCHEDULER_ENV = "QMRI_SCHEDULER"
CONTAINER_SHA256_ENV = "QMRI_CONTAINER_SHA256"


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    """Return a stable SHA-256 of a JSON-serializable value (keys sorted)."""
    payload = json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _git_state(directory: Path) -> Dict[str, Any]:
    """Return the commit and dirty flag of the git checkout holding ``directory``."""

    def _git(*args: str) -> Optional[str]:
        try:
            result = subprocess.run(
                ["git", "-C", str(directory), *args],
                capture_output=True, text=True, timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = _git("rev-parse", "HEAD")
    if not commit:
        return {"git_commit": None, "git_dirty": None}
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": commit, "git_dirty": bool(status) if status is not None else None}


def runtime_identity() -> Dict[str, Any]:
    """Describe the code and container a run executes in."""
    from qmri_neuropipe import __version__ as package_version

    code = {"package_version": package_version, **_git_state(Path(__file__).resolve().parent)}
    identity: Dict[str, Any] = {"code": code, "container": container_identity()}
    scheduler = os.environ.get(SCHEDULER_ENV)
    if scheduler:
        # Set by the parallel runner when parallel.retries / timeout_hours are used.
        try:
            identity["scheduler"] = json.loads(scheduler)
        except ValueError:
            identity["scheduler"] = {"raw": scheduler}
    return identity


def container_identity() -> Optional[Dict[str, Any]]:
    """Describe the Apptainer image this process runs in, or ``None`` outside one."""
    image = (
        os.environ.get(CONTAINER_IMAGE_ENV)
        or os.environ.get("APPTAINER_CONTAINER")
        or os.environ.get("SINGULARITY_CONTAINER")
    )
    if not image:
        return None
    return {
        "image": image,
        "sha256": os.environ.get(CONTAINER_SHA256_ENV) or None,
        "name": os.environ.get("APPTAINER_NAME") or os.environ.get("SINGULARITY_NAME"),
    }


class ProvenanceTracker:
    """
    Track processing provenance for reproducibility.
    
    Records all information needed to reproduce pipeline execution:
    - Pipeline metadata (name, version)
    - Processing steps with parameters
    - Input/output files with checksums
    - Software environment
    - Execution timing
    
    Attributes:
        output_dir: Directory for saving provenance file
        provenance: Dictionary containing all provenance data
    
    Example:
        >>> tracker = ProvenanceTracker(
        ...     output_dir=Path('/data/derivatives'),
        ...     pipeline_name='dmri-pipeline',
        ...     pipeline_version='2.0.0'
        ... )
        >>> 
        >>> tracker.log_step(
        ...     step_name='denoising',
        ...     inputs={'dwi': '/data/sub-01/dwi.nii.gz'},
        ...     outputs={'denoised': '/data/derivatives/denoised.nii.gz'},
        ...     parameters={'method': 'mppca'}
        ... )
        >>> 
        >>> tracker.save()
    """
    
    def __init__(
        self,
        output_dir: Path,
        pipeline_name: str,
        pipeline_version: str
    ):
        """
        Initialize provenance tracker.
        
        Args:
            output_dir: Directory for saving provenance file
            pipeline_name: Name of the pipeline
            pipeline_version: Version of the pipeline
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize provenance record
        self.provenance = {
            'pipeline': {
                'name': pipeline_name,
                'version': pipeline_version,
                'url': 'https://github.com/Developing-Brain-Imaging-Lab/qmri-neuropipe'
            },
            'execution': {
                'start_time': datetime.now().isoformat(),
                'end_time': None,
                'duration_seconds': None
            },
            'environment': self._get_environment(),
            'runtime': runtime_identity(),
            'steps': []
        }
        
        logger.debug(f"Initialized provenance tracker for {pipeline_name} v{pipeline_version}")
    
    def _get_environment(self) -> Dict[str, Any]:
        """
        Capture execution environment details.
        
        Returns:
            Dictionary with environment information
        """
        env = {
            'python': {
                'version': sys.version,
                'executable': sys.executable
            },
            'platform': {
                'system': platform.system(),
                'release': platform.release(),
                'version': platform.version(),
                'machine': platform.machine(),
                'processor': platform.processor(),
                'node': platform.node()
            },
            'dependencies': self._get_dependencies()
        }
        
        return env
    
    def _get_dependencies(self) -> Dict[str, str]:
        """
        Get versions of key dependencies.
        
        Returns:
            Dictionary mapping package names to versions
        """
        deps = {}
        
        # Python packages
        packages = [
            'numpy', 'scipy', 'nibabel', 'dipy', 'nilearn',
            'nipype', 'bids', 'pybids'
        ]
        
        for package in packages:
            try:
                mod = __import__(package)
                version = getattr(mod, '__version__', 'unknown')
                deps[package] = version
            except ImportError:
                deps[package] = 'not installed'
        
        # External tools (FSL, ANTs, FreeSurfer)
        external_tools = {
            'fsl': ['fslversion'],
            'ants': ['antsRegistration', '--version'],
            'freesurfer': ['mri_convert', '--version'],
            'mrtrix3': ['mrconvert', '--version']
        }
        
        for tool, cmd in external_tools.items():
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                # Extract version from output (first line usually)
                version = result.stdout.split('\n')[0] if result.stdout else 'unknown'
                deps[tool] = version
            except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.CalledProcessError):
                deps[tool] = 'not found'
        
        return deps
    
    def log_step(
        self,
        step_name: str,
        inputs: Dict[str, Any],
        outputs: Dict[str, Any],
        parameters: Dict[str, Any],
        duration: Optional[float] = None,
        commands: Optional[list[dict]] = None,
    ) -> None:
        """
        Log a processing step with full provenance.
        
        Args:
            step_name: Name of the processing step
            inputs: Dictionary of input files/data
            outputs: Dictionary of output files/data
            parameters: Processing parameters used
            duration: Optional execution duration in seconds
            commands: Optional command records captured during this step
        
        Example:
            >>> tracker.log_step(
            ...     step_name='brain_extraction',
            ...     inputs={'image': '/data/T1w.nii.gz'},
            ...     outputs={'mask': '/data/mask.nii.gz'},
            ...     parameters={'method': 'bet', 'threshold': 0.5},
            ...     duration=15.3
            ... )
        """
        step_record = {
            'step': step_name,
            'timestamp': datetime.now().isoformat(),
            'inputs': self._process_io_dict(inputs),
            'outputs': self._process_io_dict(outputs),
            'parameters': parameters
        }
        
        if duration is not None:
            step_record['duration_seconds'] = duration
        if commands:
            step_record['commands'] = commands
        
        self.provenance['steps'].append(step_record)
        
        logger.debug(f"Logged provenance for step: {step_name}")
    
    def _process_io_dict(self, io_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process input/output dictionary to add file checksums.
        
        Args:
            io_dict: Dictionary of file paths or data
        
        Returns:
            Processed dictionary with checksums
        """
        processed = {}
        
        for key, value in io_dict.items():
            if isinstance(value, (str, Path)):
                # Avoid long strings that are definitely not paths (fixes OSError: File name too long)
                if isinstance(value, str) and (len(value) > 1024 or '{' in value or '\n' in value):
                    processed[key] = value
                    continue
                    
                try:
                    filepath = Path(value)
                    if filepath.exists() and filepath.is_file():
                        processed[key] = {
                            'path': str(filepath),
                            'checksum': self._compute_checksum(filepath),
                            'checksum_algorithm': CHECKSUM_ALGORITHM,
                        }
                    else:
                        processed[key] = str(filepath)
                except OSError:
                    # Handle "File name too long" or other path errors
                    processed[key] = str(value)
            else:
                processed[key] = str(value)
        
        return processed
    
    def _compute_checksum(self, filepath: Path) -> str:
        """
        Compute the SHA-256 checksum of a file.

        Args:
            filepath: Path to file

        Returns:
            SHA-256 hex digest, or 'checksum_failed' if the file cannot be read
        """
        try:
            return sha256_file(filepath)
        except Exception as e:
            logger.warning(f"Failed to compute checksum for {filepath}: {e}")
            return 'checksum_failed'

    def set_config(self, config: Dict[str, Any]) -> None:
        """Record the resolved run configuration and its SHA-256."""
        self.provenance['config'] = config
        self.provenance['config_sha256'] = sha256_json(config)

    def step_count(self) -> int:
        """Number of steps logged so far; pass to ``save_run`` as ``first_step``."""
        return len(self.provenance['steps'])

    def save_run(
        self,
        path: Path,
        *,
        subject: str,
        session: Optional[str],
        status: str,
        started: datetime,
        first_step: int = 0,
        error: Optional[str] = None,
    ) -> Path:
        """
        Write the provenance of one subject/session run to ``path``.

        Only the steps logged since ``first_step`` are included, so one
        tracker shared across subjects writes one record per subject. The
        file is written to a temporary name and renamed into place.
        """
        ended = datetime.now()
        record = {
            key: value for key, value in self.provenance.items()
            if key not in {'steps', 'execution'}
        }
        record['subject'] = subject
        record['session'] = session
        record['execution'] = {
            'start_time': started.isoformat(),
            'end_time': ended.isoformat(),
            'duration_seconds': (ended - started).total_seconds(),
            'status': status,
            'error': error,
        }
        record['steps'] = self.provenance['steps'][first_step:]

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump(record, stream, indent=2, default=str)
                stream.write("\n")
            os.replace(temp_name, path)
        except BaseException:
            Path(temp_name).unlink(missing_ok=True)
            raise
        logger.info(f"Saved provenance to {path}")
        return path
    
    def add_metadata(self, key: str, value: Any) -> None:
        """
        Add custom metadata to provenance record.
        
        Args:
            key: Metadata key
            value: Metadata value
        
        Example:
            >>> tracker.add_metadata('dataset_name', 'My Study')
            >>> tracker.add_metadata('n_subjects', 50)
        """
        if 'metadata' not in self.provenance:
            self.provenance['metadata'] = {}
        
        self.provenance['metadata'][key] = value
    
    def save(self, filename: str = 'provenance.json') -> None:
        """
        Save provenance record to JSON file.
        
        Args:
            filename: Name of provenance file
        
        Example:
            >>> tracker.save()  # Saves to provenance.json
            >>> tracker.save('sub-01_provenance.json')  # Custom name
        """
        # Update end time
        self.provenance['execution']['end_time'] = datetime.now().isoformat()
        
        # Calculate duration
        start = datetime.fromisoformat(self.provenance['execution']['start_time'])
        end = datetime.fromisoformat(self.provenance['execution']['end_time'])
        duration = (end - start).total_seconds()
        self.provenance['execution']['duration_seconds'] = duration
        
        # Save to file
        provenance_file = self.output_dir / filename
        with open(provenance_file, 'w') as f:
            json.dump(self.provenance, f, indent=2)
        
        logger.info(f"Saved provenance to {provenance_file}")
    
    @staticmethod
    def load(provenance_file: Path) -> Dict[str, Any]:
        """
        Load provenance record from file.
        
        Args:
            provenance_file: Path to provenance JSON file
        
        Returns:
            Provenance dictionary
        
        Example:
            >>> prov = ProvenanceTracker.load(Path('provenance.json'))
            >>> print(prov['pipeline']['name'])
        """
        with open(provenance_file) as f:
            return json.load(f)
    
    @staticmethod
    def compare_provenance(
        prov1: Dict[str, Any],
        prov2: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Compare two provenance records.
        
        Useful for checking if two datasets were processed identically.
        
        Args:
            prov1: First provenance record
            prov2: Second provenance record
        
        Returns:
            Dictionary with comparison results
        
        Example:
            >>> prov1 = ProvenanceTracker.load(Path('sub-01_provenance.json'))
            >>> prov2 = ProvenanceTracker.load(Path('sub-02_provenance.json'))
            >>> diff = ProvenanceTracker.compare_provenance(prov1, prov2)
            >>> if diff['identical']:
            ...     print("Same processing")
        """
        comparison = {
            'identical': True,
            'differences': []
        }
        
        # Compare pipeline versions
        if prov1['pipeline']['version'] != prov2['pipeline']['version']:
            comparison['identical'] = False
            comparison['differences'].append({
                'field': 'pipeline.version',
                'value1': prov1['pipeline']['version'],
                'value2': prov2['pipeline']['version']
            })
        
        # Compare number of steps
        if len(prov1['steps']) != len(prov2['steps']):
            comparison['identical'] = False
            comparison['differences'].append({
                'field': 'n_steps',
                'value1': len(prov1['steps']),
                'value2': len(prov2['steps'])
            })
        
        # Compare step parameters
        for i, (step1, step2) in enumerate(zip(prov1['steps'], prov2['steps'])):
            if step1['step'] != step2['step']:
                comparison['identical'] = False
                comparison['differences'].append({
                    'field': f'steps[{i}].name',
                    'value1': step1['step'],
                    'value2': step2['step']
                })
            
            if step1['parameters'] != step2['parameters']:
                comparison['identical'] = False
                comparison['differences'].append({
                    'field': f'steps[{i}].parameters',
                    'value1': step1['parameters'],
                    'value2': step2['parameters']
                })
        
        return comparison
    
    def generate_report(self, output_file: Path = None) -> str:
        """
        Generate human-readable provenance report.
        
        Args:
            output_file: Optional file to save report to
        
        Returns:
            Report string
        
        Example:
            >>> report = tracker.generate_report()
            >>> print(report)
            >>> 
            >>> # Save to file
            >>> tracker.generate_report(Path('provenance_report.txt'))
        """
        lines = []
        
        lines.append("=" * 70)
        lines.append(f"PROVENANCE REPORT")
        lines.append("=" * 70)
        lines.append("")
        
        # Pipeline info
        lines.append("Pipeline Information:")
        lines.append(f"  Name: {self.provenance['pipeline']['name']}")
        lines.append(f"  Version: {self.provenance['pipeline']['version']}")
        lines.append("")
        
        # Execution info
        lines.append("Execution Information:")
        lines.append(f"  Start: {self.provenance['execution']['start_time']}")
        if self.provenance['execution']['end_time']:
            lines.append(f"  End: {self.provenance['execution']['end_time']}")
            duration = self.provenance['execution']['duration_seconds']
            lines.append(f"  Duration: {duration:.1f} seconds ({duration/60:.1f} minutes)")
        lines.append("")
        
        # Environment
        lines.append("Environment:")
        lines.append(f"  Python: {self.provenance['environment']['python']['version'].split()[0]}")
        lines.append(f"  Platform: {self.provenance['environment']['platform']['system']} "
                    f"{self.provenance['environment']['platform']['release']}")
        lines.append("")
        
        # Dependencies
        lines.append("Key Dependencies:")
        for pkg, version in self.provenance['environment']['dependencies'].items():
            lines.append(f"  {pkg}: {version}")
        lines.append("")
        
        # Processing steps
        lines.append(f"Processing Steps ({len(self.provenance['steps'])} total):")
        for i, step in enumerate(self.provenance['steps'], 1):
            lines.append(f"  {i}. {step['step']}")
            if 'duration_seconds' in step:
                lines.append(f"     Duration: {step['duration_seconds']:.1f}s")
            lines.append(f"     Parameters: {step['parameters']}")
        
        lines.append("")
        lines.append("=" * 70)
        
        report = "\n".join(lines)
        
        if output_file:
            with open(output_file, 'w') as f:
                f.write(report)
            logger.info(f"Saved provenance report to {output_file}")
        
        return report


# Module version
__version__ = '2.0.0'
