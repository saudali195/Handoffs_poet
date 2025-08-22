from agents import Agent, Runner  # removed Trace import
from connection import config
import asyncio

# Poet Agent - Generates or Processes Poems
poet_agent = Agent(
    name="Poet Agent",
    instructions="""You're a Poet Agent. Your task is to generate or process a two-stanza poem.
    Poems can be lyric, narrative, or dramatic. 
    If you're asked without a poem, generate a short two-stanza poem on emotions."""
)

# Analyst Agent - Analyzes the Poem (general focus on emotions & style)
analyst_agent = Agent(
    name="Analyst Agent",
    instructions="""You're an Analyst Agent. Your task is to focus on emotions,
    feelings, musicality, structure of the poem, its mood, rhythm, and personal voice."""
)

# Narrative Analyst Agent
narrative_analyst_agent = Agent(
    name="Narrative Analyst Agent",
    instructions="""You're a Narrative Analyst Agent. Your task is to analyze the narrative structure of the poem,
    focusing on plot, characters, and setting. Provide insights into how these elements contribute to the overall meaning."""
)

# Dramatic Analyst Agent
dramatic_analyst_agent = Agent(
    name="Dramatic Analyst Agent",
    instructions="""You're a Dramatic Analyst Agent. Your task is to analyze the dramatic elements of the poem,
    focusing on dialogue, conflict, and emotional intensity. Provide insights into how these elements
    contribute to the overall impact of the poem."""
)

# Custom Parent Agent with post-process logic
class CustomParentAgent(Agent):
    async def run(self, input, config):
        # Step 1: Send to Poet Agent
        poet_output = await poet_agent.run(input, config)

        # Step 2: Detect type of poem
        poem_text = poet_output.output.lower()

        if "dialogue" in poem_text or "voice" in poem_text or "stage" in poem_text:
            next_agent = dramatic_analyst_agent
        elif "story" in poem_text or "character" in poem_text or "event" in poem_text:
            next_agent = narrative_analyst_agent
        else:
            next_agent = analyst_agent

        # Step 3: Send to correct Analyst Agent
        final_output = await next_agent.run(poet_output.output, config)
        return final_output

# Use a Custom Parent Agent
parent_agent = CustomParentAgent(
    name="Parent Orchestrator Agent",
    instructions="""You're an Orchestrator Agent for Poetry Tasks.
    When given a request poem, first delegate to the poet agent to generate or process poems.
    After receiving a poem, detect whether it's lyric, narrative, or dramatic poetry.
    Delegate the poem to the corresponding analyst agent for further analysis.
    If the type is unclear and/or multiple types apply, delegate to all analyst agents for comprehensive analysis.
    If the query is not about poetry, respond with a message indicating that the request is outside your scope.""",
    handoffs=[poet_agent, analyst_agent, narrative_analyst_agent, dramatic_analyst_agent],
)

# Runner Class
async def main():
    poem_or_query = """
    The sun sets over the hills,
    casting a golden glow on the fields.

    The wind whispers secrets to the trees,
    as the stars begin to twinkle in the sky.
    """

    result = await Runner.run(
        parent_agent,
        poem_or_query,
        run_config=config
    )

    print("--- Final Result ---")
    print(result.final_output)
    print("--- Last Agent ---")
    print(result.last_agent.name)

if __name__ == "__main__":
    asyncio.run(main())
