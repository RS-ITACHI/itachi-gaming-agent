"""Writes /kaggle/working/agent.py for the Generalist Gaming Agent Kaggle code competition."""
from pathlib import Path

AGENT_CODE = Path(__file__).with_name("agent.py").read_text(encoding="utf-8") if Path(__file__).with_name("agent.py").exists() else ""

if __name__ == "__main__":
    out = Path("/kaggle/working/agent.py") if Path("/kaggle/working").exists() else Path("agent_out.py")
    if AGENT_CODE:
        out.write_text(AGENT_CODE, encoding="utf-8")
        print(f"WROTE {out} ({len(AGENT_CODE)} bytes)")
    else:
        raise RuntimeError("Missing embedded agent code")
