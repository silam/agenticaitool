import google.generativeai as genai

genai.configure(api_key="AIzaSyDhRlz2xkBU5bpG6v05bjHVNR-dXtx-bkU")


MODEL="gemini-2.5-flash"

#-------------------------
# TOOL DEFINITION
#-------------------------

def calculator(expr: str):
    bad=["import","os","sys","__", "eval", "exec"]

    if any(b in expr.lower() for b in bad):
        return {"Error":"blocked unsafe expression"}
    try:
        return {"result":eval(expr)}
    except Exception as e:
        return {"error": str(e)}
    

#-------------------------
# Fake Condo Tenant Database
#----------------------------


TENANTS = [
    {"name":"Alice Johnson", "apartment": "12A", "owner": True},
    {"name":"Bob Smith", "apartment": "8C", "owner": False},
    {"name":"Carla Mendes", "apartment": "20B", "owner": True},

]

def tenant_lookup(name: str):
    for t in TENANTS:
        if t["name"].lower() == name.lower():
            return {"found": True, "tenant": t}
    return {"found": False}


def tenant_list(_):
    return {"tenants": TENANTS}

def tenant_is_owner(name: str):
    for t in TENANTS:
        if t["name"].lower() == name.lower():
            return {"name": name, "is_owner": t["owner"]}
    return {"Error": "tenant not found"}

#Register tools in python

TOOLS = {
    "calculator": calculator,
    "tenant_lookup": tenant_lookup,
    "tenant_list": tenant_list,
    "tenant_is_owner": tenant_is_owner
}


#Register tools for GEMINI

GEMINI_TOOLS = [{
    "function_declarations": [
        {
            "name": "calculator",
            "description": "Safely evaluate math expression",
            "parameters": {
                "type": "object",
                "properties": {
                    "input": {
                        "type":"string"
                    }
                },
                "required": ["input"]

            }
        },


        {
            "name": "tenant_lookup",
            "description": "Look up a condo tenant by full name",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type":"string"
                    }
                },
                "required": ["name"]
            }
        },

        {
            "name": "tenant_list",
            "description": "List all tenants",
            "parameters": {
                "type": "object",
                "properties": {
                    "dummy": {
                        "type":"string"
                    }
                },
                "required": []
            }
        },

        {
            "name": "tenant_is_owner",
            "description": "Check if a tenant is an owner",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type":"string"
                    }
                },
                "required": ["name"]
            }
        },
    ]
}]


class Memory:
    def __init__(self):
        self.data = {}
    def set(self, k,v): self.data[k] = v

    def get(self,k): return self.data.get(k)

memory = Memory()

def llm(prompt, tools=None):
    model = genai.GenerativeModel(MODEL, tools=tools)
    return model.generate_content(prompt)

# Agent Loop
def agent_loop(goal, max_steps=3):
    history = memory.get("history") or []

    for step in range(max_steps):
        print(f"\n---STEP {step + 1} ---")

        response = llm(
            f"""
            You are an agent. Your goal: {goal}

            Previous Results: {history}

            use the relevant tools: calculator, tenant_lookup, tenant_list, tenant_is_owner.
            
            Return your final answer explicitly as: "Final <answer>"
            """,
            tools=GEMINI_TOOLS
        )

        #detect tool call
        tool_call = None
        parts = response.candidates[0].content.parts

        for part in parts:
            if hasattr(part, "function_call"):
                tool_call = part.function_call

        if tool_call:
            tool_name = tool_call.name
            args = tool_call.args
            arg_value = list(args.values())[0] if args else None

            result = TOOLS[tool_name](arg_value)

            print(f"Tool '{tool_name}' used -> input = {arg_value} -> {result}")

            #wrap result consistently

            if tool_name == "tenant_is_owner":
                step_result = {"is_owner": result.get("is_owner")}
            elif tool_name == "calculator":
                step_result = {"value": result.get("result")}
            else:
                step_result = result

            history.app(step_result)
            memory.set("history", history)
            return step_result
        
        # Fallback when no tool is called

        if "present both" in goal.lower() or "record both" in goal.lower():
            combined = {}
            for h in history:
                if isinstance(h, dict):
                    combined.update(h)
            history.append(combined)
            memory.set("history", history)
            print("Using combined results from history")
            return combined
        
        #fallback check FINAL
        text = response.text.strip()
        if text.startswith("Final"):
            answer = text.replace("Final:", "").strip()
            history.append(answer)
            memory.set("history", history)
            print("Agent Finished")
            return answer
    #fallback
    return history[-1] if history else "Failed to finish in time"
    
# End Agent Loop


#---------------------------------------------------------
# SMPLER PLANNER
#---------------------------------------------------------



def plan(goal):
    p = llm("Break this task into 3 short steps: \n{goal}")
    print(p.text)
    return p.text


#-----------------------------------------------------
# SIMPLE Reflextion
#-----------------------------------------------------

def reflect(answer, context=None):
    prompt = f"""
        Step: {context}
        Answer: {answer}

        Is this answer correct for the step? Respond ONLY with YES or NO
    """
    r = llm(prompt)
    print("reflection:", r.text)

#-----------------------------------------------------
# Multi Agent Orchestration
#-----------------------------------------------------

def multi_agent(goal):
    print("\n---PLANNING---")
    
    
    steps_text = plan(goal)

    steps = [s for s in steps_text.split("\n") if s.strip() and s.strip()[0] in "123"]

    results = []

    last_result = None

    for step in steps:
        print(f"\n====== WORKER exceute {step}=====")
        result = agent_loop(step)
        last_result = result
        results.append(result)

        print("\n==== REVIER === ")
        reflect(result, context=step)
    print("\n=== FINAL resutl ====")

    return results


#---------------------------------------
# DEMO
#========================================

if __name__ == "__main__":
    goal = "is Bod Smith an owner"

    print(multi_agent(goal))
