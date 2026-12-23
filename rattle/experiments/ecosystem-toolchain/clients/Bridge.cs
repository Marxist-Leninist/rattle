using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
if (args.Length != 3) throw new ArgumentException("PYTHON BRIDGE WORKER");
var input = Encoding.UTF8.GetBytes("hello from .NET\n");
var info = new ProcessStartInfo(args[0]) {
    UseShellExecute = false, RedirectStandardInput = true,
    RedirectStandardOutput = true
};
info.ArgumentList.Add(args[1]);
info.ArgumentList.Add(args[2]);
using var child = Process.Start(info) ?? throw new Exception("worker launch failed");
child.StandardInput.BaseStream.Write(input);
child.StandardInput.Close();
using var output = new MemoryStream();
child.StandardOutput.BaseStream.CopyTo(output);
child.WaitForExit();
if (child.ExitCode != 0 || !input.SequenceEqual(output.ToArray()))
    throw new Exception("worker failed or echo mismatch");
Console.OpenStandardOutput().Write(output.ToArray());
