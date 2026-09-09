from xihevideo_causal_qa.tools.causal.adapters.base import MappingLocalizationAdapter


class OcrLocalizationAdapter(MappingLocalizationAdapter):
    locator_role = "ocr"


__all__ = ["OcrLocalizationAdapter"]
