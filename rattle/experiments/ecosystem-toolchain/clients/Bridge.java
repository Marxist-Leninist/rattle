import java.nio.charset.StandardCharsets;
import java.util.Arrays;
public final class Bridge {
    public static void main(String[] args) throws Exception {
        if (args.length != 3) throw new IllegalArgumentException("PYTHON BRIDGE WORKER");
        byte[] input = "hello from JVM\n".getBytes(StandardCharsets.UTF_8);
        Process child = new ProcessBuilder(args[0], args[1], args[2])
            .redirectError(ProcessBuilder.Redirect.INHERIT).start();
        try (var sink = child.getOutputStream()) {
            sink.write(input);
        }
        byte[] output = child.getInputStream().readNBytes(4097);
        if (child.waitFor() != 0 || !Arrays.equals(input, output))
            throw new IllegalStateException("worker failed or echo mismatch");
        System.out.write(output);
    }
}
