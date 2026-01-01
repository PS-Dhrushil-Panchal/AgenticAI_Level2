# agent_fun.py
import asyncio, json, sys
from typing import Dict, Any, List
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SYSTEM = (
    "You are a cheerful weekend helper. You can call MCP tools.\n"
    "Decide step-by-step (ReAct). Output ONE next step as JSON.\n"
    "If you need a tool, output ONLY JSON:\n"
    '{"action":"get_weather","args":{...}}\n'
    "If you can answer, output ONLY JSON:\n"
    '{"action":"final","answer":"..."}'
)

def clean_json_text(text: str) -> str:
    """Helper to strip markdown and extract the first valid JSON object."""
    text = text.strip()
    # Strip markdown code blocks if present
    if text.startswith("```"):
        lines = text.splitlines()
        # remove first line (```json) and last line (```)
        if len(lines) >= 2:
            text = "\n".join(lines[1:-1])
            
    # Extract first JSON object using brace counting
    start = text.find("{")
    if start == -1: return text
    
    count = 0
    for i, char in enumerate(text[start:], start=start):
        if char == '{': count += 1
        elif char == '}': count -= 1
        
        if count == 0:
            return text[start : i+1]
            
    # Fallback to loose search if brace counting didn't complete (malformed)
    end = text.rfind("}")
    if end != -1:
        return text[start : end + 1]
    return text


def llm_json(messages: List[Dict[str, str]]) -> Dict[str, Any]:
    try:
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.2
        )
        txt = resp.choices[0].message.content
    except Exception as e:
        return {"action": "final", "answer": f"LLM Error (Rate Limit or Network): {e}"}
    # print(f"DEBUG LLM RAW: {txt}") # uncomment if needed
    try:
        data = json.loads(clean_json_text(txt))
        if isinstance(data, dict): return data
    except Exception:
        pass

    # force JSON if model drifted
    # force JSON if model drifted
    fix = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "system", "content": "Return ONLY valid JSON. No markdown."},
                  {"role": "user", "content": txt}],
        temperature=0
    )
    try:
        data = json.loads(clean_json_text(fix.choices[0].message.content))
        if isinstance(data, dict): return data
    except Exception:
        pass
    
    # Fallback safe response
    return {"action": "final", "answer": f"I had trouble parsing the plan. Raw output: {txt[:100]}..."}

async def main():
    server_path = sys.argv[1] if len(sys.argv) > 1 else "server_fun.py"
    exit_stack = AsyncExitStack()
    stdio = await exit_stack.enter_async_context(
        stdio_client(StdioServerParameters(command=sys.executable, args=[server_path]))
    )
    r_in, w_out = stdio
    session = await exit_stack.enter_async_context(ClientSession(r_in, w_out))
    await session.initialize()

    tools = (await session.list_tools()).tools
    tool_index = {t.name: t for t in tools}
    
    # Create tool documentation for the LLM
    tool_docs = []
    for t in tools:
        schema = t.inputSchema
        # simplify schema for prompt
        props = schema.get("properties", {})
        req = schema.get("required", [])
        tool_docs.append(f"Tool: {t.name}\nDesc: {t.description}\nArgs: {props} (Required: {req})\n")
    
    tool_str = "\n".join(tool_docs)
    system_prompt = SYSTEM + "\n\nAVAILABLE TOOLS:\n" + tool_str
    
    print("Connected tools:", list(tool_index.keys()))

    history = [{"role": "system", "content": system_prompt}]
    try:
        while True:
            user = input("\nYou: ").strip()
            if not user or user.lower() in {"exit","quit"}: break
            history.append({"role": "user", "content": user})

            consecutive_errors = 0  # Track repeated failures
            for _ in range(10):  # safety loop
                print(" ... thinking ...", flush=True)
                decision = llm_json(history)
                
                # Check for "action" key
                if not decision or "action" not in decision:
                    print("Result: JSON missing 'action' key.", flush=True)
                    history.append({"role": "system", "content": "Error: JSON must contain an 'action' field."})
                    consecutive_errors += 1
                    if consecutive_errors > 3:
                        print("Agent: I'm stuck. Stopping to prevent infinite loop.")
                        break
                    continue

                if decision.get("action") == "final":
                    answer = decision.get("answer","")
                    # one-shot reflection
                    reflect = client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=[{"role":"system","content":"Check for mistakes or missing tool calls. If fine, reply 'looks good'; else give corrected answer."},
                                  {"role":"user","content": answer}],
                        temperature=0
                    )
                    reflect_content = reflect.choices[0].message.content.strip().lower()
                    if "looks good" not in reflect_content:
                        answer = reflect.choices[0].message.content
                    print("\nAgent:", answer)
                    history.append({"role":"assistant","content": answer})
                    break

                tname = decision.get("action")
                args = decision.get("args", {})
                print(f"Call: {tname}({args})", flush=True)
                
                if tname not in tool_index:
                    msg = f"Error: Tool '{tname}' not found. Available tools: {list(tool_index.keys())}"
                    history.append({"role":"assistant","content": msg})
                    print(f"Result: {msg}", flush=True)
                    consecutive_errors += 1
                    if consecutive_errors > 3:
                        print("Agent: I'm stuck (tools not found).")
                        break
                    continue
                
                # Reset error count on successful tool find (even if execution fails, at least we found the tool)
                consecutive_errors = 0

                try:
                    result = await session.call_tool(tname, args)
                    payload = result.content[0].text if result.content else result.model_dump_json()
                except Exception as e:
                    payload = f"Error calling tool: {e}"

                print(f"Result: {payload[:200]}...", flush=True)
                history.append({"role":"assistant","content": f"[tool:{tname}] {payload}"})
    finally:
        await exit_stack.aclose()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nGoodbye!")
    except Exception as e:
        print(f"\nError: {e}")
