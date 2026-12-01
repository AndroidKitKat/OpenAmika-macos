// Copyright (c) 2026 MekaHime Inc.
// SPDX-License-Identifier: MIT
//
// launch.py --check writes logs/preflight.json (Report.save): one check per line of its report. The app reads it to
// decide whether a setup would help, and which one.
import Foundation

public enum CheckLevel: String, Equatable, Sendable {
    case ok, warn, err
}

public struct PreflightCheck: Equatable, Sendable {
    public let level: CheckLevel
    public let name: String
    public let detail: String

    public init(level: CheckLevel, name: String, detail: String) {
        self.level = level
        self.name = name
        self.detail = detail
    }
}

/// The two setups the app can run for the person.
public enum SetupKind: Equatable, Sendable, CaseIterable {
    case core    // scripts/setup_macos.sh: environments, models, settings.json, this app
    case voice   // scripts/setup_tts.py: her voice server, voice and Live2D model, behind her license

    public var title: String {
        switch self {
        case .core: return "Set up her brain, ears, memory and eyes"
        case .voice: return "Install her voice and her Live2D model"
        }
    }
}

/// What the pre-flight found that stops her, and which setups fix it.
public struct SetupAdvice: Equatable, Sendable {
    public let problems: [PreflightCheck]
    public let fixes: [SetupKind]          // core first: the voice setup needs the core's settings.json

    public init(problems: [PreflightCheck], fixes: [SetupKind]) {
        self.problems = problems
        self.fixes = fixes
    }
}

public enum Preflight {
    /// logs/preflight.json's checks; nil when it is not the launcher's report.
    public static func parse(_ data: Data) -> [PreflightCheck]? {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let checks = object["checks"] as? [[String: Any]] else { return nil }
        return checks.compactMap { check in
            guard let name = check["name"] as? String else { return nil }
            let level = CheckLevel(rawValue: check["level"] as? String ?? "") ?? .warn
            return PreflightCheck(level: level, name: name, detail: check["detail"] as? String ?? "")
        }
    }

    static let voiceChecks: Set<String> = ["TTS (voice)", "her voice", "Live2D model", "paper doll"]

    /// Which setup fixes a red check: the fix the check names, else the part it is about. nil: neither does (a port
    /// another program holds, a broken tools.json): the person reads it and decides.
    public static func fix(for check: PreflightCheck) -> SetupKind? {
        if check.detail.contains("setup_tts") || voiceChecks.contains(check.name) { return .voice }
        if check.detail.contains("setup_macos") || check.detail.contains("setup_core") { return .core }
        if check.name.hasSuffix(" python") || check.name.hasSuffix(" imports") || check.name.hasSuffix(" check")
            || check.name == "required files" { return .core }
        return nil
    }

    /// nil when nothing is red: she starts.
    public static func advise(_ checks: [PreflightCheck]) -> SetupAdvice? {
        let problems = checks.filter { $0.level == .err }
        guard !problems.isEmpty else { return nil }
        let wanted = Set(problems.compactMap(fix))
        return SetupAdvice(problems: problems, fixes: SetupKind.allCases.filter(wanted.contains))
    }
}
