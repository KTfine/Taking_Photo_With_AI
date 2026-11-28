"""Editable wording for the built-in photography prompts."""

from dataclasses import dataclass, fields
import json
from pathlib import Path

from .paths import PROJECT_ROOT


DEFAULT_PROMPT_CONFIG = PROJECT_ROOT / "prompt_settings.json"


@dataclass(frozen=True)
class PromptSettings:
    character_name: str
    character_persona: str
    response_language: str
    experiment_response_language: str
    speaking_style: str
    guidance_rules: str
    co_photo_behavior: str
    guidance_observation: str
    co_photo_observation: str


def load_prompt_settings(path: Path = DEFAULT_PROMPT_CONFIG) -> PromptSettings:
    try:
        values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(values, dict):
            raise ValueError("顶层应为 JSON 对象")
        expected = {field.name for field in fields(PromptSettings)}
        if missing := sorted(expected - values.keys()):
            raise ValueError("缺少字段 " + ", ".join(missing))
        if unknown := sorted(values.keys() - expected):
            raise ValueError("未知字段 " + ", ".join(unknown))
        rules = values["guidance_rules"]
        if not isinstance(rules, list) or not all(isinstance(rule, str) for rule in rules):
            raise ValueError("guidance_rules 应为字符串数组")
        values["guidance_rules"] = "\n".join(rules)
        for key, value in values.items():
            if not isinstance(value, str):
                raise ValueError(f"{key} 应为字符串")
        return PromptSettings(**values)
    except (OSError, ValueError) as exc:
        raise ValueError(f"无法读取提示词配置 {path}：{exc}") from exc


def add_prompt_options(parser):
    parser.add_argument("--prompt-config", type=Path, default=DEFAULT_PROMPT_CONFIG,
                        help="UTF-8 JSON for the built-in prompts (default: %(default)s)")
    parser.add_argument("--character-name", help="character name used in conversation")
    parser.add_argument("--character-persona", help="one-run personality text")
    parser.set_defaults(prompt_settings=None)


def load_prompt_options(parser, args):
    try:
        args.prompt_settings = load_prompt_settings(args.prompt_config)
    except ValueError as exc:
        parser.error(str(exc))
    if args.character_persona is None:
        args.character_persona = args.prompt_settings.character_persona
