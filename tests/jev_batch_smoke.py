from decisionrag.jev import JEV_MODEL, Judgment, select_options
from decisionrag.vectors import OLLAMA_URL


def main() -> None:
    retired: Judgment = {"key": "retired", "prompt": "本人已经退休了吗？", "options": {"yes": "本人明确已经退休"}}
    sealed: Judgment = {"key": "sealed", "prompt": "本人账户已经封存了吗？", "options": {"yes": "明确已封存"}}
    context: dict[str, str] = {"用户问题": "我昨天办完退休手续了。"}
    assert select_options([retired], context, OLLAMA_URL, JEV_MODEL) == {"retired": "yes"}
    assert select_options([retired, sealed], context, OLLAMA_URL, JEV_MODEL) == {"retired": "yes", "sealed": None}


if __name__ == "__main__":
    main()
