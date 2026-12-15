// projects/dotnet/runner/Runner.cs — run every entry point of a compiled
// fused test, by reflection.
//
// The JIT test suite's tests are xunit methods: `[Fact] public static int
// TestEntryPoint()` returning 100 for a pass, or `void` methods that throw
// through Assert. The suite runs them through generated wrappers; a fused
// child has the entry points of both parents, so this runner finds them
// all instead: every [Fact]/[ConditionalFact] method, every [Theory] with
// [InlineData] rows, and a static Main. Each runs in its own try/catch, so
// one failing test does not hide the other's code from the JIT.
//
// Each outcome is one line on stdout:
//     FFE-RESULT <Type>.<Method>[#row] ret=<value>    (or exc=<exception type>)
// Exception messages and stack traces are left out: they carry line
// numbers and addresses, and the driver compares these lines across two
// runs under different JIT configurations (projects/dotnet/driver.py).
//
// Usage: corerun Runner.dll <test.dll>
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.Loader;
using System.Threading.Tasks;

public static class FfeRunner
{
    static readonly string[] EntryAttrs = { "FactAttribute", "ConditionalFactAttribute", "TheoryAttribute",
                                            "ConditionalTheoryAttribute" };
    static readonly string[] SkipAttrs = { "ActiveIssueAttribute", "SkipOnCoreClrAttribute",
                                           "SkipOnMonoAttribute", "SkipOnPlatformAttribute" };

    static string Fmt(object v)
    {
        if (v == null) return "null";
        if (v is double d) return BitConverter.DoubleToInt64Bits(d).ToString("x");
        if (v is float f) return BitConverter.SingleToInt32Bits(f).ToString("x");
        if (v is Task) return "task";
        string s = v.ToString();
        // A type's default ToString is its name, which is stable; anything
        // longer is cut so one line stays one line.
        s = s.Replace('\n', ' ').Replace('\r', ' ');
        return s.Length > 200 ? s.Substring(0, 200) : s;
    }

    static bool HasAttr(MethodInfo m, string[] names)
    {
        foreach (var a in m.CustomAttributes)
            if (Array.IndexOf(names, a.AttributeType.Name) >= 0) return true;
        return false;
    }

    static string Unwrap(Exception e)
    {
        while ((e is TargetInvocationException || e is AggregateException) && e.InnerException != null)
            e = e.InnerException;
        return e.GetType().FullName;
    }

    static void Invoke(MethodInfo m, object[] args, string label)
    {
        string outcome;
        try
        {
            object target = null;
            if (!m.IsStatic)
            {
                target = Activator.CreateInstance(m.DeclaringType, nonPublic: true);
            }
            object r = m.Invoke(target, args);
            if (r is Task t)
            {
                if (!t.Wait(TimeSpan.FromSeconds(20))) { outcome = "timeout"; goto done; }
                var p = t.GetType().GetProperty("Result");
                r = (p != null && t.GetType().IsGenericType) ? p.GetValue(t) : null;
            }
            (target as IDisposable)?.Dispose();
            outcome = m.ReturnType == typeof(void) || m.ReturnType == typeof(Task) ? "ret=void" : "ret=" + Fmt(r);
        }
        catch (Exception e)
        {
            outcome = "exc=" + Unwrap(e);
        }
    done:
        Console.Out.Flush();
        Console.WriteLine($"FFE-RESULT {label} {outcome}");
        Console.Out.Flush();
    }

    static object Convert(object v, Type t)
    {
        if (v == null || t.IsInstanceOfType(v)) return v;
        try
        {
            if (t.IsEnum) return Enum.ToObject(t, v);
            return System.Convert.ChangeType(v, Nullable.GetUnderlyingType(t) ?? t);
        }
        catch { return v; }
    }

    public static int Main(string[] argv)
    {
        if (argv.Length < 1) { Console.Error.WriteLine("usage: Runner <test.dll>"); return 2; }
        // xunit, TestLibrary: next to the runner (setup.py copies them
        // there) when Core_Root does not have them.
        string[] dirs = { AppContext.BaseDirectory, Path.GetDirectoryName(Path.GetFullPath(argv[0])) };
        AssemblyLoadContext.Default.Resolving += (ctx, name) =>
        {
            foreach (var d in dirs)
            {
                string p = Path.Combine(d, name.Name + ".dll");
                if (File.Exists(p)) return ctx.LoadFromAssemblyPath(p);
            }
            return null;
        };
        Assembly asm = AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.GetFullPath(argv[0]));
        Type[] types;
        try { types = asm.GetTypes(); }
        catch (ReflectionTypeLoadException e)
        {
            Console.WriteLine("FFE-RESULT <load> exc=" + e.GetType().FullName);
            types = e.Types.Where(x => x != null).ToArray();
        }
        var flags = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static |
                    BindingFlags.Instance | BindingFlags.DeclaredOnly;
        var entries = new List<MethodInfo>();
        foreach (var t in types.OrderBy(x => x.MetadataToken))
        {
            if (t.IsGenericTypeDefinition || t.IsAbstract && !t.IsSealed) continue;
            foreach (var m in t.GetMethods(flags).OrderBy(x => x.MetadataToken))
            {
                if (m.IsGenericMethodDefinition || HasAttr(m, SkipAttrs)) continue;
                bool isEntry = HasAttr(m, EntryAttrs);
                if (!isEntry && m.IsStatic && m.Name == "Main" && m != typeof(FfeRunner).GetMethod("Main"))
                {
                    var ps = m.GetParameters();
                    isEntry = ps.Length == 0 || (ps.Length == 1 && ps[0].ParameterType == typeof(string[]));
                }
                if (isEntry) entries.Add(m);
            }
        }
        foreach (var m in entries)
        {
            string label = m.DeclaringType.FullName + "." + m.Name;
            var ps = m.GetParameters();
            if (ps.Length == 0)
            {
                Invoke(m, null, label);
                continue;
            }
            if (m.Name == "Main" && ps.Length == 1)
            {
                Invoke(m, new object[] { new string[0] }, label);
                continue;
            }
            int row = 0;
            foreach (var a in m.CustomAttributes.Where(x => x.AttributeType.Name == "InlineDataAttribute"))
            {
                var raw = a.ConstructorArguments.Count == 1 &&
                          a.ConstructorArguments[0].Value is IReadOnlyCollection<CustomAttributeTypedArgument> col
                    ? col.Select(x => x.Value).ToArray()
                    : a.ConstructorArguments.Select(x => x.Value).ToArray();
                if (raw.Length != ps.Length) continue;
                var args = raw.Select((v, i) => Convert(v, ps[i].ParameterType)).ToArray();
                Invoke(m, args, label + "#" + row++);
            }
        }
        Console.WriteLine($"FFE-DONE {entries.Count}");
        return 0;
    }
}
