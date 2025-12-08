import { z } from "zod";
import { ChatAnthropic } from "@langchain/anthropic";
import { tool } from "@langchain/core/tools";
import { HumanMessage, ToolMessage } from "@langchain/core/messages";

// TOOL 1: Multiply two numbers
const multiply = tool(
  ({ a, b }) => {
    console.log("✓ Multiply tool called with", a, b);
    return a * b;
  },
  {
    name: "multiply",
    description: "Multiply two numbers together",
    schema: z.object({
      a: z.number().describe("First number"),
      b: z.number().describe("Second number"),
    }),
  }
);

// TOOL 2: Get activity suggestion when bored
const getActivity = tool(
  async ({ type }) => {
    console.log("✓ Bored API tool called!", type ? `Type: ${type}` : "Random activity");
    
    const url = type === "random" || !type
      ? "https://bored-api.appbrewery.com/random"
      : `https://bored-api.appbrewery.com/filter?type=${type}`;
    
    const response = await fetch(url);
    const data = await response.json();
    
    // Handle both single activity and array responses
    const activity = Array.isArray(data) ? data[0] : data;
    
    return `Activity: ${activity.activity} (Type: ${activity.type}, Participants: ${activity.participants}, Price level: ${activity.price})`;
  },
  {
    name: "get_activity",
    description: "Get a random activity suggestion when bored. Use type='random' for any activity, or specify: education, recreational, social, diy, charity, cooking, relaxation, music, or busywork.",
    schema: z.object({
      type: z.string().describe("Activity type").default("random")
    }),
  }
);

// Helper function to execute tools
async function executeTool(toolCall, tools) {
  const tool = tools.find(t => t.name === toolCall.name);
  if (!tool) {
    throw new Error(`Tool ${toolCall.name} not found`);
  }
  const result = await tool.invoke(toolCall.args);
  return result;
}

// Agent loop that actually executes tools
async function runAgentWithTools(llm, tools, userMessage) {
  const messages = [new HumanMessage(userMessage)];
  
  while (true) {
    const response = await llm.invoke(messages);
    messages.push(response);
    
    if (!response.tool_calls || response.tool_calls.length === 0) {
      return {
        finalResponse: response.content,
        allMessages: messages
      };
    }
    
    for (const toolCall of response.tool_calls) {
      console.log(`\n🔧 Executing tool: ${toolCall.name}`);
      console.log(`   Args:`, toolCall.args);
      
      const result = await executeTool(toolCall, tools);
      
      console.log(`   Result:`, result);
      
      messages.push(new ToolMessage({
        content: String(result),
        tool_call_id: toolCall.id
      }));
    }
  }
}

async function main() {
  if (!process.env.ANTHROPIC_API_KEY) {
    console.error("❌ Set ANTHROPIC_API_KEY in your environment before running.");
    console.error("   Get your FREE credits at: https://console.anthropic.com/");
    process.exit(1);
  }

  const llm = new ChatAnthropic({ 
    model: "claude-3-haiku-20240307",
    temperature: 0 
  });
  const llmWithTools = llm.bindTools([multiply, getActivity]);
  const tools = [multiply, getActivity];

  console.log("=== Example 1: Multiply Tool ===");
  const result1 = await runAgentWithTools(
    llmWithTools, 
    tools, 
    "What is 47 multiplied by 89?"
  );
  console.log("\n✅ Final Answer:", result1.finalResponse);

  console.log("\n\n=== Example 2: Bored API Tool (Random) ===");
  const result2 = await runAgentWithTools(
    llmWithTools,
    tools,
    "I'm bored, what should I do?"
  );
  console.log("\n✅ Final Answer:", result2.finalResponse);

  console.log("\n\n=== Example 3: Bored API Tool (Social Activity) ===");
  const result3 = await runAgentWithTools(
    llmWithTools,
    tools,
    "Suggest a social activity for me to do"
  );
  console.log("\n✅ Final Answer:", result3.finalResponse);
}

main().catch((err) => {
  console.error("❌ Error:", err);
  process.exit(1);
});