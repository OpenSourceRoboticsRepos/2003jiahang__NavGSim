"""Pieces that eval/nonlearning_agents_smooth.py leaves to the user, supplied without editing it.

* The module imports llava.mm_utils (UniNaVid / LLaMA-VID, not part of the repository) although the
  collection branch never calls it: install_llava_stub() registers an empty stand-in module.
* location_2_map / map_2_location are TODO stubs; these follow the example in their docstrings
  (row = (max_y - y) / pixel, col = (x - min_x) / pixel).
"""
import sys
import types


def install_llava_stub():
    llava = types.ModuleType("llava")
    mm_utils = types.ModuleType("llava.mm_utils")
    mm_utils.tokenizer_image_token = None
    mm_utils.get_model_name_from_path = None
    mm_utils.KeywordsStoppingCriteria = None
    llava.mm_utils = mm_utils
    sys.modules.setdefault("llava", llava)
    sys.modules.setdefault("llava.mm_utils", mm_utils)


def location_2_map(self, location):
    return (int((self.max_y - location[1]) / self.pixel_y), int((location[0] - self.min_x) / self.pixel_x))


def map_2_location(self, map_index):
    return (self.min_x + map_index[1] * self.pixel_x, self.max_y - map_index[0] * self.pixel_y)


def load_navgsim_eval():
    """Import eval.nonlearning_agents_smooth with the stub and the coordinate functions in place."""
    install_llava_stub()
    import eval.nonlearning_agents_smooth as nav  # pylint: disable=import-outside-toplevel
    agent = nav.LMVidAgnet_special_token_seperator_multi_step
    agent.location_2_map = location_2_map
    agent.map_2_location = map_2_location
    return nav
