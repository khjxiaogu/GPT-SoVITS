# meta_params.py
"""读取角色 meta.json 里的合成参数（top_k / top_p / temperature 等）。

WebUI 与 localemp 共用：WebUI 在切换角色时把参数载入“合成参数”控件，
localemp 直接按角色参数合成。所有字段都是可选的，缺省时使用与界面
一致的默认值；同时兼容 topk / topp / temp 这种不带下划线的写法。
"""

import math

# 与 WebUI“合成参数”默认值保持一致
SYNTH_DEFAULTS = {
    "text_language": "中文",
    "top_k": 30,
    "top_p": 0.6,
    "temperature": 0.6,
    "speed": 1.0,
    "sentence_gap_ms": 300,
    "segment_gap_ms": 500,
    "use_asr": True,
}

_META_KEYS = {
    "text_language": ("text_language", "language", "lang"),
    "top_k": ("top_k", "topk", "top-k"),
    "top_p": ("top_p", "topp", "top-p"),
    "temperature": ("temperature", "temp"),
    "speed": ("speed", "speed_factor"),
    "sentence_gap_ms": ("sentence_gap_ms", "sentence_gap"),
    "segment_gap_ms": ("segment_gap_ms", "segment_gap"),
    "use_asr": ("use_asr", "asr"),
}

_TRUE_VALUES = {"1", "true", "yes", "on", "y", "t"}
_FALSE_VALUES = {"", "0", "false", "no", "off", "n", "f"}


def _first(meta, keys):
    """按别名顺序取第一个存在的字段值。"""
    for key in keys:
        if key in meta and meta[key] is not None:
            return meta[key]
    return None


def _number(meta, keys, default, minimum, maximum):
    value = _first(meta, keys)
    if isinstance(value, str) and not value.strip():
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return round(min(max(number, minimum), maximum), 2)


def _integer(meta, keys, default, minimum, maximum):
    value = _first(meta, keys)
    if isinstance(value, str) and not value.strip():
        return default
    try:
        number = int(round(float(value)))
    except (TypeError, ValueError):
        return default
    return min(max(number, minimum), maximum)


def _boolean(meta, keys, default):
    value = _first(meta, keys)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_VALUES:
            return True
        if text in _FALSE_VALUES:
            return False
    return default


def _language(meta, keys, default, choices):
    value = _first(meta, keys)
    if not isinstance(value, str):
        return default
    value = value.strip()
    if not value:
        return default
    if choices and value not in choices:
        return default
    return value


def read_synthesis_params(meta, language_choices=None, default_language="中文"):
    """
    从 meta 字典解析合成参数。

    :param meta:             meta.json 内容（dict）；不是 dict 时全部用默认值
    :param language_choices: 合法语种列表（通常为 dict_language 的键）；None 不校验
    :param default_language: meta 没写或语种非法时的默认值
    :return: 包含全部合成参数的 dict
    """
    params = dict(SYNTH_DEFAULTS)
    choices = list(language_choices) if language_choices is not None else None
    # 界面语种可能被 i18n 翻译，default_language 不在列表时退回第一个合法值
    fallback = default_language
    if choices and fallback not in choices:
        fallback = choices[0]
    params["text_language"] = fallback
    if not isinstance(meta, dict):
        return params

    params["text_language"] = _language(
        meta, _META_KEYS["text_language"], fallback, choices
    )
    params["top_k"] = _integer(
        meta, _META_KEYS["top_k"], SYNTH_DEFAULTS["top_k"], 1, 100
    )
    params["top_p"] = _number(
        meta, _META_KEYS["top_p"], SYNTH_DEFAULTS["top_p"], 0.0, 1.0
    )
    params["temperature"] = _number(
        meta, _META_KEYS["temperature"], SYNTH_DEFAULTS["temperature"], 0.0, 1.0
    )
    # speed 仅作为该角色的基准语速；localemp 还会与每段 speed 相乘
    params["speed"] = _number(
        meta, _META_KEYS["speed"], SYNTH_DEFAULTS["speed"], 0.5, 2.0
    )
    params["sentence_gap_ms"] = _integer(
        meta,
        _META_KEYS["sentence_gap_ms"],
        SYNTH_DEFAULTS["sentence_gap_ms"],
        0,
        1500,
    )
    params["segment_gap_ms"] = _integer(
        meta,
        _META_KEYS["segment_gap_ms"],
        SYNTH_DEFAULTS["segment_gap_ms"],
        0,
        3000,
    )
    params["use_asr"] = _boolean(
        meta, _META_KEYS["use_asr"], SYNTH_DEFAULTS["use_asr"]
    )
    return params
