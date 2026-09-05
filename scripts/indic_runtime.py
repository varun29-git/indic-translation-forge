"""Compatibility and readiness helpers for the Indic translation runtime."""

from __future__ import annotations


def create_indic_processor():
    """Return IndicTransToolkit's processor across its supported import layouts."""
    # IndicTransToolkit 1.1.1 imports this legacy re-export while loading its
    # package root.  Transformers 5 retains the class but no longer exposes it
    # from ``tokenization_utils``.  Provide the equivalent public class before
    # importing the toolkit; this changes no tokenizer/model behavior.
    try:
        import transformers.tokenization_utils as tokenization_utils
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
        if not hasattr(tokenization_utils, "PreTrainedTokenizerBase"):
            tokenization_utils.PreTrainedTokenizerBase = PreTrainedTokenizerBase
    except ImportError:
        pass
    try:
        from IndicTransToolkit.processor import IndicProcessor
    except ImportError as processor_error:
        try:
            from IndicTransToolkit import IndicProcessor
        except ImportError as package_error:
            raise RuntimeError(
                "IndicTransToolkit is required for model-compatible preprocessing and postprocessing. "
                "Install the tested package into the worker image before launching translation."
            ) from package_error
        del processor_error
    return IndicProcessor(inference=True)


def load_indic_nlp():
    """Load the small Indic NLP surface used for auditing, without normalization."""
    try:
        from indicnlp.tokenize import indic_tokenize, sentence_tokenize
    except ImportError as error:
        raise RuntimeError(
            "indic-nlp-library is required for the production quality audit. "
            "Install it and configure INDIC_RESOURCES_PATH if the installed modules require resources."
        ) from error
    return sentence_tokenize, indic_tokenize
