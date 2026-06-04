#include <jni.h>
#include <sys/stat.h>
#include <string>
#include <vector>

#include "MNN/MNNDefine.h"

namespace {

bool exists(const std::string& path) {
    struct stat buffer {};
    return stat(path.c_str(), &buffer) == 0;
}

long long fileSize(const std::string& path) {
    struct stat buffer {};
    if (stat(path.c_str(), &buffer) != 0) {
        return -1;
    }
    return static_cast<long long>(buffer.st_size);
}

std::string parentDir(const std::string& path) {
    const auto pos = path.find_last_of('/');
    if (pos == std::string::npos) {
        return ".";
    }
    return path.substr(0, pos);
}

} // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_local_phototaggermnn_MainActivity_stringFromJNI(
        JNIEnv* env,
        jobject /* this */) {
    std::string hello = "MNN runtime " + std::string(MNN_VERSION);
    return env->NewStringUTF(hello.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_local_phototaggermnn_MainActivity_nativeRuntimeInfo(
        JNIEnv* env,
        jobject /* this */) {
    std::string info = "MNN loaded: " + std::string(MNN_VERSION) + "\nABI: arm64-v8a";
    return env->NewStringUTF(info.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_local_phototaggermnn_MainActivity_nativeCheckModel(
        JNIEnv* env,
        jobject /* this */,
        jstring configPath) {
    const char* rawPath = env->GetStringUTFChars(configPath, nullptr);
    std::string config(rawPath == nullptr ? "" : rawPath);
    if (rawPath != nullptr) {
        env->ReleaseStringUTFChars(configPath, rawPath);
    }

    if (config.empty()) {
        return env->NewStringUTF("Model config path is empty.");
    }

    const std::string dir = parentDir(config);
    std::vector<std::string> required = {
            "config.json",
            "llm.mnn",
            "llm.mnn.json",
            "llm.mnn.weight",
            "llm_config.json",
            "tokenizer.txt",
            "visual.mnn",
            "visual.mnn.weight",
    };

    std::string report = "Model path: " + dir + "\n";
    bool ok = true;
    for (const auto& name : required) {
        const std::string path = dir + "/" + name;
        const bool present = exists(path);
        ok = ok && present;
        report += present ? "[ok] " : "[missing] ";
        report += name;
        if (present) {
            report += " (" + std::to_string(fileSize(path)) + " bytes)";
        }
        report += "\n";
    }

    report += ok
              ? "Ready for Llm::createLLM(config.json)."
              : "Run scripts/push_qwen3_vl_2b_to_device.sh after installing the app.";
    return env->NewStringUTF(report.c_str());
}
