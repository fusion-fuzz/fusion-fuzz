// projects/kotlin/server/KcServer.java — a warm kotlinc.
//
// A fresh `kotlinc` spends 5-6 s per file, nearly all of it loading and
// JIT-warming the compiler. This keeps one compiler JVM alive and compiles
// one request per line on stdin:
//
//     arg1 \t arg2 \t ... \n        (exactly the kotlinc command line)
//
// and answers on stdout with
//
//     <<FFL-BEGIN>>
//     ...everything the compiler printed...
//     <<FFL-END rc=N>>
//
// N is the compiler's ExitCode (0 OK, 1 compilation error, 2 internal
// error, 3 script error) or 2 for a Throwable that escaped it. Each
// request runs on a new thread with a large stack, so deep recursion in
// the compiler on deeply nested input is not a stack overflow of the
// server's main thread. The driver (projects/kotlin/driver.py) restarts
// the server on a timeout and after a fixed number of requests, so state
// one compilation leaves behind cannot accumulate.
import java.io.*;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;

public final class KcServer {
    public static void main(String[] argv) throws Exception {
        Class<?> cls = Class.forName("org.jetbrains.kotlin.cli.jvm.K2JVMCompiler");
        Object compiler = cls.getDeclaredConstructor().newInstance();
        Method exec = cls.getMethod("exec", PrintStream.class, String[].class);
        PrintStream protocol = new PrintStream(new FileOutputStream(FileDescriptor.out), true, "UTF-8");
        BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        protocol.println("<<FFL-READY>>");
        String line;
        while ((line = in.readLine()) != null) {
            final String[] args = line.split("\t");
            final ByteArrayOutputStream buf = new ByteArrayOutputStream();
            final PrintStream cap = new PrintStream(buf, true, "UTF-8");
            final int[] rc = {2};
            PrintStream oldOut = System.out, oldErr = System.err;
            System.setOut(cap);
            System.setErr(cap);
            Thread t = new Thread(null, () -> {
                try {
                    Object code = exec.invoke(compiler, cap, args);
                    rc[0] = ((Enum<?>) code).ordinal() == 0 ? 0 : codeOf((Enum<?>) code);
                } catch (Throwable e) {
                    Throwable c = e instanceof java.lang.reflect.InvocationTargetException && e.getCause() != null
                            ? e.getCause() : e;
                    cap.println("exception: escaped the compiler:");
                    c.printStackTrace(cap);
                    rc[0] = c instanceof OutOfMemoryError ? 137 : 2;
                }
            }, "kc", 512L << 20);
            t.start();
            t.join();
            System.setOut(oldOut);
            System.setErr(oldErr);
            cap.flush();
            protocol.println("<<FFL-BEGIN>>");
            protocol.print(buf.toString("UTF-8"));
            protocol.println();
            protocol.println("<<FFL-END rc=" + rc[0] + ">>");
        }
    }

    // ExitCode: OK, COMPILATION_ERROR, INTERNAL_ERROR, SCRIPT_EXECUTION_ERROR,
    // OOM_ERROR — mapped to what kotlinc itself exits with.
    private static int codeOf(Enum<?> code) {
        switch (code.name()) {
            case "OK": return 0;
            case "COMPILATION_ERROR": return 1;
            case "INTERNAL_ERROR": return 2;
            case "SCRIPT_EXECUTION_ERROR": return 3;
            case "OOM_ERROR": return 137;
            default: return 2;
        }
    }
}
