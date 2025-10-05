// Program.cs
using System;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Azure.AI.OpenAI;
using Azure.Identity;
using Microsoft.Agents.AI;
using Microsoft.Extensions.AI;
using OpenAI;

namespace AgentMemoryDemo
{
    // Modelo para almacenar los recuerdos del usuario
    internal sealed class UserInfo
    {
        public string? UserName { get; set; }
        public int? UserAge { get; set; }
    }

    // Proveedor de contexto (memoria del agente)
    internal sealed class UserInfoMemory : AIContextProvider
    {
        private readonly IChatClient _chatClient;
        public UserInfo UserInfo { get; set; }

        public UserInfoMemory(IChatClient chatClient, UserInfo? userInfo = null)
        {
            _chatClient = chatClient;
            UserInfo = userInfo ?? new UserInfo();
        }

        // Constructor usado cuando se reanuda un hilo desde estado serializado
        public UserInfoMemory(IChatClient chatClient, JsonElement serializedState, JsonSerializerOptions? jsonOptions = null)
        {
            _chatClient = chatClient;
            UserInfo = serializedState.ValueKind == JsonValueKind.Object
                ? serializedState.Deserialize<UserInfo>(jsonOptions) ?? new UserInfo()
                : new UserInfo();
        }

        // Se ejecuta después de que el agente recibe la respuesta
        public override async ValueTask InvokedAsync(InvokedContext context, CancellationToken cancellationToken = default)
        {
            bool needName = UserInfo.UserName is null;
            bool needAge = UserInfo.UserAge is null;

            if ((needName || needAge) && context.RequestMessages.Any(m => m.Role == ChatRole.User))
            {
                // ✅ API actual: no se pasa CancellationToken, sino solo messages y ChatOptions
                var result = await _chatClient.GetResponseAsync<UserInfo>(
                    context.RequestMessages,
                    new ChatOptions
                    {
                        Instructions = "Extract the user's name and age from the message if present. " +
                                       "Return JSON { \"UserName\": string|null, \"UserAge\": number|null }."
                    });

                UserInfo.UserName ??= result.Result?.UserName;
                UserInfo.UserAge ??= result.Result?.UserAge;
            }
        }

        // Se ejecuta antes de que el agente llame al servicio de inferencia
        public override ValueTask<AIContext> InvokingAsync(InvokingContext context, CancellationToken cancellationToken = default)
        {
            var sb = new StringBuilder();

            sb.AppendLine(UserInfo.UserName is null
                ? "Ask the user for their name and politely decline to answer other questions until they provide it."
                : $"The user's name is {UserInfo.UserName}.");

            sb.AppendLine(UserInfo.UserAge is null
                ? "Ask the user for their age and politely decline to answer other questions until they provide it."
                : $"The user's age is {UserInfo.UserAge}.");

            return new ValueTask<AIContext>(new AIContext { Instructions = sb.ToString() });
        }

        // Serialización del estado (para persistir la memoria)
        public override JsonElement Serialize(JsonSerializerOptions? jsonSerializerOptions = null) =>
            JsonSerializer.SerializeToElement(UserInfo, jsonSerializerOptions);
    }

    internal class Program
    {
        private static async Task Main()
        {
            // Crear el cliente de chat de Azure OpenAI
            var chatClient = new AzureOpenAIClient(
                    new Uri("https://myaiserviceluiscoco.openai.azure.com"),
                    new AzureCliCredential())
                .GetChatClient("gpt-4o-mini");

            // Crear el agente y adjuntar el proveedor de memoria
            AIAgent agent = chatClient.CreateAIAgent(new ChatClientAgentOptions
            {
                Instructions = "You are a friendly assistant. Always address the user by their name.",
                AIContextProviderFactory = ctx => new UserInfoMemory(
                    chatClient.AsIChatClient(),
                    ctx.SerializedState,
                    ctx.JsonSerializerOptions)
            });

            // Crear un nuevo hilo de conversación
            AgentThread thread = agent.GetNewThread();

            // Conversación multiturno: el agente usará su “memoria”
            Console.WriteLine(await agent.RunAsync("Hello, what is the square root of 9?", thread));
            Console.WriteLine(await agent.RunAsync("My name is Maria.", thread));
            Console.WriteLine(await agent.RunAsync("I am 25 years old.", thread));

            // Acceder a la memoria actual
            var memory = thread.GetService<UserInfoMemory>()?.UserInfo;
            Console.WriteLine($"\nMEMORY -> User Name: {memory?.UserName}");
            Console.WriteLine($"MEMORY -> User Age: {memory?.UserAge}");
        }
    }
}
