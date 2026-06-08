#include <jni.h>
#include <android/bitmap.h>
#include <android/log.h>
#include <sys/stat.h>
#include <chrono>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "MNN/MNNDefine.h"
#include "MNN/expr/ExecutorScope.hpp"
#include "MNN/expr/NeuralNetWorkOp.hpp"
#include "llm/llm.hpp"

#define APP_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "PhotoTaggerMNN", __VA_ARGS__)
#define APP_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "PhotoTaggerMNN", __VA_ARGS__)

namespace {

std::mutex gMutex;
std::unique_ptr<MNN::Transformer::Llm> gLlm;
std::string gLoadedConfigPath;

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

std::string jstringToString(JNIEnv* env, jstring value) {
    if (value == nullptr) {
        return "";
    }
    const char* raw = env->GetStringUTFChars(value, nullptr);
    std::string result(raw == nullptr ? "" : raw);
    if (raw != nullptr) {
        env->ReleaseStringUTFChars(value, raw);
    }
    return result;
}

std::string elapsedMs(std::chrono::steady_clock::time_point start) {
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start).count();
    return std::to_string(ms) + " ms";
}

const char* statusName(MNN::Transformer::LlmStatus status) {
    using MNN::Transformer::LlmStatus;
    switch (status) {
        case LlmStatus::NOT_LOADED:
            return "NOT_LOADED";
        case LlmStatus::RUNNING:
            return "RUNNING";
        case LlmStatus::NORMAL_FINISHED:
            return "NORMAL_FINISHED";
        case LlmStatus::MAX_TOKENS_FINISHED:
            return "MAX_TOKENS_FINISHED";
        case LlmStatus::USER_CANCEL:
            return "USER_CANCEL";
        case LlmStatus::INTERNAL_ERROR:
            return "INTERNAL_ERROR";
        case LlmStatus::TIMEOUT:
            return "TIMEOUT";
    }
    return "UNKNOWN";
}

MNN::Express::VARP bitmapToBgrVar(JNIEnv* env, jobject bitmap, std::string& error) {
    AndroidBitmapInfo info {};
    if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS) {
        error = "AndroidBitmap_getInfo failed.";
        return nullptr;
    }
    if (info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
        error = "Bitmap must be ARGB_8888/RGBA_8888.";
        return nullptr;
    }

    void* pixels = nullptr;
    if (AndroidBitmap_lockPixels(env, bitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS || pixels == nullptr) {
        error = "AndroidBitmap_lockPixels failed.";
        return nullptr;
    }

    std::vector<uint8_t> bgr(static_cast<size_t>(info.width) * info.height * 3);
    auto* src = static_cast<uint8_t*>(pixels);
    for (uint32_t y = 0; y < info.height; ++y) {
        auto* row = src + y * info.stride;
        for (uint32_t x = 0; x < info.width; ++x) {
            const size_t rgba = static_cast<size_t>(x) * 4;
            const size_t dst = (static_cast<size_t>(y) * info.width + x) * 3;
            bgr[dst + 0] = row[rgba + 2];
            bgr[dst + 1] = row[rgba + 1];
            bgr[dst + 2] = row[rgba + 0];
        }
    }
    AndroidBitmap_unlockPixels(env, bitmap);

    APP_LOGI("bitmap converted: %ux%u -> BGR tensor", info.width, info.height);
    return MNN::Express::_Const(
            bgr.data(),
            {static_cast<int>(info.height), static_cast<int>(info.width), 3},
            MNN::Express::NHWC,
            halide_type_of<uint8_t>());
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

extern "C" JNIEXPORT jstring JNICALL
Java_com_local_phototaggermnn_MainActivity_nativeLoadModel(
        JNIEnv* env,
        jobject /* this */,
        jstring configPath,
        jstring cachePath) {
    std::lock_guard<std::mutex> lock(gMutex);
    const auto start = std::chrono::steady_clock::now();
    const std::string config = jstringToString(env, configPath);
    const std::string cache = jstringToString(env, cachePath);
    APP_LOGI("nativeLoadModel start config=%s cache=%s", config.c_str(), cache.c_str());

    if (!exists(config)) {
        const std::string error = "Config not found: " + config;
        APP_LOGE("%s", error.c_str());
        return env->NewStringUTF(error.c_str());
    }
    if (gLlm != nullptr && gLoadedConfigPath == config) {
        const std::string ok = "Model already loaded: " + config;
        APP_LOGI("%s", ok.c_str());
        return env->NewStringUTF(ok.c_str());
    }

    gLlm.reset(MNN::Transformer::Llm::createLLM(config));
    if (gLlm == nullptr) {
        const std::string error = "Llm::createLLM failed.";
        APP_LOGE("%s", error.c_str());
        return env->NewStringUTF(error.c_str());
    }

    std::string runtimeConfig =
            "{\"use_mmap\":true,"
            "\"tmp_path\":\"" + cache + "\","
            "\"backend_type\":\"cpu\","
            "\"thread_num\":4,"
            "\"precision\":\"low\","
            "\"memory\":\"low\","
            "\"power\":\"high\","
            "\"max_new_tokens\":512,"
            "\"async\":false}";
    gLlm->set_config(runtimeConfig);
    APP_LOGI("nativeLoadModel set_config=%s", runtimeConfig.c_str());

    if (!gLlm->load()) {
        gLlm.reset();
        gLoadedConfigPath.clear();
        const std::string error = "llm->load() failed after " + elapsedMs(start);
        APP_LOGE("%s", error.c_str());
        return env->NewStringUTF(error.c_str());
    }

    gLoadedConfigPath = config;
    const std::string ok = "Model loaded in " + elapsedMs(start);
    APP_LOGI("%s", ok.c_str());
    return env->NewStringUTF(ok.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_local_phototaggermnn_MainActivity_nativeGenerate(
        JNIEnv* env,
        jobject /* this */,
        jstring prompt,
        jobject bitmap,
        jint maxNewTokens) {
    std::lock_guard<std::mutex> lock(gMutex);
    const auto start = std::chrono::steady_clock::now();
    const std::string promptText = jstringToString(env, prompt);
    APP_LOGI("nativeGenerate start prompt_length=%zu has_bitmap=%d max_tokens=%d",
             promptText.size(), bitmap != nullptr, maxNewTokens);

    if (gLlm == nullptr) {
        const std::string error = "Model is not loaded. Tap Load model first.";
        APP_LOGE("%s", error.c_str());
        return env->NewStringUTF(error.c_str());
    }
    if (promptText.empty()) {
        const std::string error = "Prompt is empty.";
        APP_LOGE("%s", error.c_str());
        return env->NewStringUTF(error.c_str());
    }

    try {
        MNN::Express::ExecutorScope scope(MNN::Express::Executor::getGlobalExecutor());
        gLlm->reset();
        std::ostringstream output;
        const int tokenLimit = maxNewTokens > 0 ? maxNewTokens : 128;

        if (bitmap != nullptr) {
            std::string imageError;
            auto imageVar = bitmapToBgrVar(env, bitmap, imageError);
            if (imageVar == nullptr) {
                const std::string error = "Image conversion failed: " + imageError;
                APP_LOGE("%s", error.c_str());
                return env->NewStringUTF(error.c_str());
            }

            MNN::Transformer::MultimodalPrompt input;
            input.prompt_template = "<img>image_0</img>\n" + promptText;
            MNN::Transformer::PromptImagePart imagePart;
            imagePart.image_data = imageVar;
            imagePart.width = 0;
            imagePart.height = 0;
            input.images["image_0"] = imagePart;
            APP_LOGI("nativeGenerate using multimodal prompt");
            gLlm->response(input, &output, "<eop>", tokenLimit);
        } else {
            APP_LOGI("nativeGenerate using text prompt");
            gLlm->response(promptText, &output, "<eop>", tokenLimit);
        }

        auto* context = gLlm->getContext();
        const std::string text = output.str();
        std::ostringstream result;
        result << text;
        if (context != nullptr) {
            result << "\n\n[metrics]"
                   << "\nfinish_status=" << statusName(context->status)
                   << "\ncurrent_token=" << context->current_token
                   << "\nprompt_len=" << context->prompt_len
                   << "\ndecode_len=" << context->gen_seq_len
                   << "\noutput_chars=" << text.size()
                   << "\nvision_ms=" << context->vision_us / 1000
                   << "\nprefill_ms=" << context->prefill_us / 1000
                   << "\ndecode_ms=" << context->decode_us / 1000
                   << "\ntotal=" << elapsedMs(start);
        }
        APP_LOGI("nativeGenerate done in %s output_chars=%zu status=%s",
                 elapsedMs(start).c_str(),
                 text.size(),
                 context != nullptr ? statusName(context->status) : "NO_CONTEXT");
        return env->NewStringUTF(result.str().c_str());
    } catch (const std::exception& e) {
        const std::string error = std::string("nativeGenerate exception: ") + e.what();
        APP_LOGE("%s", error.c_str());
        return env->NewStringUTF(error.c_str());
    } catch (...) {
        const std::string error = "nativeGenerate unknown exception.";
        APP_LOGE("%s", error.c_str());
        return env->NewStringUTF(error.c_str());
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_local_phototaggermnn_MainActivity_nativeReleaseModel(
        JNIEnv* /* env */,
        jobject /* this */) {
    std::lock_guard<std::mutex> lock(gMutex);
    APP_LOGI("nativeReleaseModel");
    gLlm.reset();
    gLoadedConfigPath.clear();
}
