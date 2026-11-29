from departmentoftransporttask.llm import GroqLLM

llm = GroqLLM()

response = llm.invoke(
    "Explain in one sentence what the UK Department for Transport does."
)

print(response.parsed)