from xihevideo_causal_qa.tools.causal.adapters.base import MappingLocalizationAdapter


class SoundLocalizationAdapter(MappingLocalizationAdapter):
    locator_role = "sound"


__all__ = ["SoundLocalizationAdapter"]
