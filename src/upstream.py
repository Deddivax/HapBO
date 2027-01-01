"""Load the pinned HapBO components from the actual source directories.

No imports of vendor.hapbo: that name need not exist as a Python package.
An explicit namespace per component avoids collisions with installed packages.
"""
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path
import sys

UPSTREAM = Path(__file__).resolve().parents[1] / "vendor" / "hapbo"
REVISION = "d371ba1bf883685e0c4c74d26fca8499ecff6963"
VENDOR_SRC = UPSTREAM / "src"

required = (
    "bayesian_optimization/bo.py",
    "bayesian_optimization/acquisition.py",
    "bayesian_optimization/candidate_sampler.py",
    "bayesian_optimization/surrogate.py",
    "prior/landscape/landscape_generator.py",
    "prior/expert_knowledge/psl_schema.py",
    "prior/expert_knowledge/psl_schema.json",
    "prior/expert_knowledge/vocabulary_card.md",
    "llm/psl_elicitor.py",
)
missing = [str(VENDOR_SRC / p) for p in required
           if not (VENDOR_SRC / p).is_file()]
if missing:
    raise FileNotFoundError(
        "Incomplete HapBO vendor directory. Extract/copy the complete "
        "vendor/hapbo folder from the light ZIP. Missing:\n"
        + "\n".join(missing)
    )


def _register_package(name, directory):
    """Expose exactly this directory as a package; never overwrite another."""
    directory = directory.resolve()
    previous = sys.modules.get(name)
    if previous is not None:
        paths = {Path(p).resolve() for p in getattr(previous, "__path__", ())}
        if paths != {directory}:
            raise ImportError(
                f"Package {name!r} is already loaded from {paths}, "
                f"expected {directory}. Restart Python in a fresh process."
            )
        return

    spec = ModuleSpec(name, loader=None, is_package=True)
    spec.submodule_search_locations = [str(directory)]
    sys.modules[name] = module_from_spec(spec)


_register_package("_theremia_hapbo_bo", VENDOR_SRC / "bayesian_optimization")
# The authors' elicitor imports prior.landscape... by this exact name.
_register_package("prior", VENDOR_SRC / "prior")
_register_package("_theremia_hapbo_llm", VENDOR_SRC / "llm")

# Import explicitly through the registered directories; no vendor package
# and no IDE-specific search paths are required.
_bo = import_module("_theremia_hapbo_bo.bo")
_sampler = import_module("_theremia_hapbo_bo.candidate_sampler")
_acquisition = import_module("_theremia_hapbo_bo.acquisition")
_compiler = import_module("prior.landscape.landscape_generator")
_schema = import_module("prior.expert_knowledge.psl_schema")
_elicitor = import_module("_theremia_hapbo_llm.psl_elicitor")

BayesianOptimization = _bo.BayesianOptimization
CandidateSampler = _sampler.CandidateSampler
ExpectedImprovement = _acquisition.ExpectedImprovement
normalize_prior = _acquisition.normalize_prior
compile_prior = _compiler.compile_prior
validate_record = _compiler.validate_record
PSL_VERSION = _compiler.PSL_VERSION
load_psl_schema = _schema.load_psl_schema
assert_schema_matches_card = _schema.assert_schema_matches_card
elicit_belief_document = _elicitor.elicit_belief_document
ElicitationError = _elicitor.ElicitationError