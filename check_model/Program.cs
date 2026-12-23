using System.Text;

string path = args.Length > 0 ? args[0] : "D:/evolve/evolang_native/examples/test.evomodel";

using var stream = File.OpenRead(path);
using var reader = new BinaryReader(stream, Encoding.UTF8);

byte[] header = reader.ReadBytes(10);
string headerStr = Encoding.ASCII.GetString(header);

if (headerStr.StartsWith("EVOSPARSE"))
{
    int context = reader.ReadInt32();
    int hidden = reader.ReadInt32();
    int completedSteps = reader.ReadInt32();
    uint sampleState = reader.ReadUInt32();
    float sparsityW1 = reader.ReadSingle();
    float sparsityW2 = reader.ReadSingle();

    Console.WriteLine($"Format: {headerStr}");
    Console.WriteLine($"Context: {context}, Hidden: {hidden}");
    Console.WriteLine($"CompletedSteps: {completedSteps}, SampleState: {sampleState}");
    Console.WriteLine($"Sparsity W1: {sparsityW1:F4}, Sparsity W2: {sparsityW2:F4}");

    // Skip the rest
    long remaining = stream.Length - stream.Position;
    Console.WriteLine($"Remaining bytes: {remaining}");
}
else if (headerStr.StartsWith("EVOMODEL"))
{
    int context = reader.ReadInt32();
    int hidden = reader.ReadInt32();
    Console.WriteLine($"Format: {headerStr}");
    Console.WriteLine($"Context: {context}, Hidden: {hidden}");
}