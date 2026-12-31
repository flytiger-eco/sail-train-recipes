# frozen_string_literal: true

# Read a checked-out tree. No Docker, network requests or recipe execution.
require 'json'
require 'open3'
require 'pathname'
require 'shellwords'
require 'yaml'

module Recipes
  # Moving a case must not change its published tag or build cache.
  LEGACY = {
    'benchmark/cosmos_framework/cosmos3' => 'cosmos3',
    'benchmark/mcore/qwen3.5' => 'qwen35',
    'benchmark/videox_fun/wan2.2' => 'wan2.2',
    'best_practice/embodied/fastwam' => 'fastwam-training',
    'best_practice/rl/qwen3.5_golongrl_slime' => 'qwen3.5-rl_golongrl_slime',
    'best_practice/rl/qwen3.5_golongrl_verl' => 'qwen3.5-rl_golongrl_verl',
    'best_practice/sft/qwen3.5' => 'qwen3.5-sft_bridge',
    'best_practice/sft/qwen3_omni' => 'qwen3omni'
  }.freeze
  CASE_PATH = %r{\A(?:benchmark|best_practice)(?:/[a-z0-9][a-z0-9_.-]*){2}\z}
  FIELDS = ['Hardware', 'Image', 'Source', 'Command', 'Results'].freeze

  def self.config(dir)
    file = "#{dir}/build.yaml"
    return {} unless File.file?(file)

    data = YAML.safe_load(File.read(file, encoding: 'UTF-8'))
    abort "Invalid keys in #{file}" unless data.is_a?(Hash) && (data.keys - %w[name build_args watch]).empty?
    data
  end

  # Local COPY/ADD sources are relative to this case. A broad COPY (including
  # COPY .) must trigger rebuilds even for scripts normally mounted at runtime.
  def self.sources(dir, dockerfile)
    dockerfile.gsub(/\\\r?\n/, ' ').lines.flat_map do |line|
      next [] unless line =~ /^\s*(COPY|ADD)\s+(.+)/i

      args = Regexp.last_match(2).strip
      next [] if args.match?(/\A(?:--\S+\s+)*--from=/)

      args = args.sub(/\A(?:--\S+\s+)+/, '')
      parts = args.start_with?('[') ? JSON.parse(args) : Shellwords.split(args)
      abort "Invalid COPY/ADD in #{dir}: #{line}" unless parts.length >= 2
      parts[0...-1].map do |src|
        next if src.match?(%r{\Ahttps?://})
        src = src.sub(%r{\A\./}, '').sub(%r{/\z}, '')
        next dir if src == '.' || src.empty? || src.include?('$')

        abort "Source outside #{dir}: #{src}" if src.start_with?('/') || src.split('/').include?('..')
        path = "#{dir}/#{src}"
        abort "Missing build input: #{path}" if Dir.glob(path, File::FNM_DOTMATCH).empty?
        path
      end.compact
    end
  end

  def self.describe(dir, overrides = {})
    abort "Invalid case path: #{dir}" unless CASE_PATH.match?(dir)
    %w[README.md Dockerfile].each do |file|
      abort "Missing #{dir}/#{file}" unless File.file?("#{dir}/#{file}")
    end
    cfg = config(dir)
    name = cfg.fetch('name', LEGACY.fetch(dir, dir.tr('/', '-')))
    # Leave room for "-candidate-<12 hex digits>-<40 character suffix>".
    abort "Invalid image name in #{dir}" unless name.is_a?(String) && name.match?(/\A[a-z0-9][a-z0-9_.-]{0,63}\z/)
    dockerfile = File.read("#{dir}/Dockerfile", encoding: 'UTF-8')
    declared = dockerfile.scan(/^\s*ARG\s+(\w+)/i).flatten
    args = cfg.fetch('build_args', {})
    abort "Expected a build_args mapping in #{dir}" unless args.is_a?(Hash)
    args = args.merge(overrides)
    args.each do |key, value|
      unless declared.include?(key) && value.is_a?(String) && !value.match?(/[\r\n\0]/)
        abort "Invalid or undeclared build argument #{key.inspect} for #{dir}"
      end
    end
    watch = cfg.fetch('watch', [])
    unless watch.is_a?(Array) && watch.all? { |s| relative_path?(s) }
      abort "Expected repository-relative watch paths in #{dir}"
    end
    inputs = %w[Dockerfile build.yaml .dockerignore Dockerfile.dockerignore patches].map { |f| "#{dir}/#{f}" }
    row = { id: dir, name: name, args: args.map { |k, v| "#{k}=#{v}" }.join("\n") }
    patterns = (inputs + sources(dir, dockerfile) + watch).map { |src| Pathname.new(src).cleanpath.to_s }
    [row, patterns]
  end

  def self.input_matches?(pattern, path)
    # Check the pattern, not only directories present in the new tree.
    # A change may delete the last file below a matching directory.
    flags = File::FNM_PATHNAME | File::FNM_DOTMATCH | File::FNM_EXTGLOB
    pattern == '.' || File.fnmatch?(pattern, path, flags) || File.fnmatch?("#{pattern}/**/*", path, flags)
  end

  def self.relative_path?(path)
    path.is_a?(String) && !path.empty? && !path.start_with?('/') && !path.split('/').include?('..')
  end

  def self.changed(base)
    return nil if base.match?(/\A0{40}\z/)
    abort 'Expected a base commit SHA' unless base.match?(/\A[0-9a-f]{40}\z/)

    paths, status = Open3.capture2('git', 'diff', '--no-renames', '--name-only', '-z', base, 'HEAD', '--')
    abort 'Could not determine changed paths' unless status.success?
    paths.split("\0")
  end

  def self.check_report(body, cases)
    # Ignore template instructions. Require a separate record per affected case.
    sections = body.gsub(/<!--.*?-->/m, '').split(/^###\s+Case:[ \t]*/).drop(1)
    cases.each do |id|
      section = sections.find { |s| s.lines.first.to_s.strip == id }
      abort "Add '### Case: #{id}' and contributor validation to the PR description" unless section
      FIELDS.each do |key|
        value = section[/^-[ \t]+#{key}:[ \t]*(.*)$/, 1].to_s.strip
        abort "Missing #{key} for #{id}" if value.empty? || value.match?(/\A(?:todo|tbd|n\/a|<.*>)\z/i)
      end
    end
  end

  def self.plan(paths, selected, overrides)
    images = []
    reports = []
    tag_owners = {}
    Dir.glob('{benchmark,best_practice}/*/*').select { |d| File.directory?(d) }.sort.each do |dir|
      row, inputs = describe(dir, dir == selected ? overrides : {})
      id = row[:id]
      [row[:name], "#{row[:name]}-latest"].each do |tag|
        abort "Duplicate image tag #{tag}: #{tag_owners[tag]} and #{id}" if tag_owners.key?(tag)
        tag_owners[tag] = id
      end
      if selected
        images << row if id == selected
        next
      end

      rebuild = paths.nil? || paths.any? do |path|
        inputs.any? { |pattern| input_matches?(pattern, path) }
      end
      images << row if rebuild
      if rebuild || paths.any? { |path| path.start_with?("#{dir}/") && !path.end_with?('.md') }
        reports << id
      end
    end
    abort 'No recipe cases found' if tag_owners.empty?
    abort "Unknown case: #{selected}" if selected && images.empty?
    [images, reports]
  end

  def self.run(mode)
    case mode
    when 'manual'
      selected = ENV.fetch('CASE_PATH')
      raw = ENV.fetch('BUILD_ARGS', '')
      overrides = raw.empty? ? {} : JSON.parse(raw)
      abort 'Build arguments must be a JSON object' unless overrides.is_a?(Hash)
      suffix = ENV.fetch('TAG_SUFFIX', '')
      abort 'Invalid candidate tag suffix' unless suffix.match?(/\A[a-zA-Z0-9_.-]{0,40}\z/)
    when 'push', 'pr', 'promote'
      paths = changed(ENV.fetch('BASE_SHA'))
    when 'all'
      paths = nil
    else
      abort 'Usage: ruby tools/ci/recipes.rb pr|push|manual|all|promote'
    end
    images, reports = plan(paths, selected, overrides || {})
    if mode == 'promote'
      # The working tree here is the latest master. An old rerun must not
      # move a stable tag back over a newer build or resurrect a deleted case.
      id = ENV.fetch('CASE_PATH')
      current = CASE_PATH.match?(id) && File.file?("#{id}/Dockerfile") && images.none? { |row| row[:id] == id }
      File.open(ENV.fetch('GITHUB_OUTPUT'), 'a') { |file| file.puts "current=#{current}" }
      return
    elsif mode == 'pr'
      event = JSON.parse(File.read(ENV.fetch('GITHUB_EVENT_PATH'), encoding: 'UTF-8'))
      body = event.dig('pull_request', 'body').to_s
      check_report(body, reports)
    end
    puts "Images: #{images.map { |row| row[:id] }.join(', ')}"
    puts "Self-test records: #{reports.join(', ')}" if mode == 'pr'
    if ENV['GITHUB_OUTPUT']
      File.open(ENV['GITHUB_OUTPUT'], 'a') do |file|
        file.puts "matrix=#{JSON.generate(include: images)}"
        file.puts "has_images=#{!images.empty?}"
      end
    end
  end
end

Recipes.run(ARGV.first) if $PROGRAM_NAME == __FILE__
