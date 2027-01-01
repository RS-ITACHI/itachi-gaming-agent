import numpy as np
from agent import Agent, Observation, ToolSpec, extract_keys_from_brief, compute_motion_centroid


def test_brief_parsing_and_motion():
    keys = extract_keys_from_brief("Use WASD to move and Space to jump.")
    assert "w" in keys and "Space" in keys

    f1 = np.zeros((64, 64, 3), dtype=np.uint8)
    f2 = f1.copy()
    f2[10:20, 45:55, :] = 255
    c = compute_motion_centroid(f1, f2)
    assert c is not None
    assert c[0] > 650  # right side motion


def test_agent_step_cycle():
    ag = Agent()
    tools = [ToolSpec(name="click"), ToolSpec(name="press_key"), ToolSpec(name="wait")]
    f = np.zeros((32, 32, 3), dtype=np.uint8)
    obs = Observation(image=f, info={"brief": "Press ArrowRight and Space to play."})
    a1 = ag.step(obs, tools)
    assert a1.tool == "click"
    for _ in range(4):
        f2 = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
        act = ag.step(Observation(image=f2, info={"brief": "Press ArrowRight and Space to play."}), tools)
        assert act.tool in {"click", "press_key", "wait"}
