from xihevideo_causal_qa.tools.causal.adapters.base import MappingLocalizationAdapter


class ObjectLocalizationAdapter(MappingLocalizationAdapter):
    locator_role = "object"


__all__ = ["ObjectLocalizationAdapter"]
