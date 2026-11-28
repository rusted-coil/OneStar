using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Windows.Forms;

namespace OneStar
{
	static class Program
	{
		static readonly Dictionary<string, Assembly> embeddedAssemblies =
			new Dictionary<string, Assembly>(StringComparer.OrdinalIgnoreCase);

		[STAThread]
		static void Main()
		{
			RegisterAssemblyResolver();
			Run();
		}

		internal static void RegisterAssemblyResolver()
		{
			AppDomain.CurrentDomain.AssemblyResolve += LoadEmbeddedAssembly;
		}

		static Assembly LoadEmbeddedAssembly(object sender, ResolveEventArgs args)
		{
			var name = new AssemblyName(args.Name).Name;
			lock (embeddedAssemblies)
			{
				if (embeddedAssemblies.TryGetValue(name, out var assembly))
					return assembly;
				using (var stream = typeof(Program).Assembly.GetManifestResourceStream("OneStar.Dependencies." + name + ".dll"))
				{
					if (stream == null) return null;
					using (var reader = new BinaryReader(stream))
						assembly = Assembly.Load(reader.ReadBytes(checked((int)stream.Length)));
				}
				embeddedAssemblies.Add(name, assembly);
				return assembly;
			}
		}

		// Main must install the resolver before the JIT loads the form and its dependencies.
		[MethodImpl(MethodImplOptions.NoInlining)]
		static void Run()
		{
			Application.EnableVisualStyles();
			Application.SetCompatibleTextRenderingDefault(false);
			MainForm mainForm = new MainForm();
			if (mainForm.IsInitialized)
			{
				Application.Run(mainForm);
			}
		}
	}
}
