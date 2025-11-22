from crewai import Agent

def create_agents():
    """
    Define multiple agents for evaluating argument strength.
    """
    evaluator_agent = Agent(
        name="Evaluator",
        role="Evaluate the strength of given arguments",
        model="gpt-4"
    )
    summarizer_agent = Agent(
        name="Summarizer",
        role="Summarize arguments in a concise way",
        model="gpt-4"
    )
    return [evaluator_agent, summarizer_agent]
