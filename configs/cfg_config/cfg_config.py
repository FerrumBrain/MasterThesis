import yaml


class CFGConfig:
    def __init__(self, cfg_config_path: str):
        with open(cfg_config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        # Whether to expand function/method bodies into per-function sub-CFGs
        # and include them under "functions" in the output JSON.
        self.expand_functions: bool = config.get("expand_functions", True)

        # Whether to collapse blocks that have no statements and only one
        # successor (i.e. "pass-through" merge nodes) to reduce clutter.
        self.collapse_empty_blocks: bool = config.get("collapse_empty_blocks", True)

        # Maximum number of statement lines to keep per block.
        # 0 = unlimited.
        self.max_stmts_per_block: int = config.get("max_stmts_per_block", 0)
