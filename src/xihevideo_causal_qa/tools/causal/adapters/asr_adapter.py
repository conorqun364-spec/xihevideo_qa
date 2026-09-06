from xihevideo_causal_qa.tools.causal.adapters.base import MappingLocalizationAdapter


class AsrLocalizationAdapter(MappingLocalizationAdapter):
    locator_role = "asr"


__all__ = ["AsrLocalizationAdapter"]
